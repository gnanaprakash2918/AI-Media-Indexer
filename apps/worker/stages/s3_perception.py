from __future__ import annotations

import asyncio
import gc
import io
import json
import logging
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import numpy as np
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.ocr_det import _to_rgb_array
from apps.worker.stages.s0_proxy import StageObjectStore
from packages.core.db.models import (
    ChunkState,
    EmotionSpan,
    Event,
    FaceTrack,
    Library,
    ModelRun,
    ObjectTrack,
    OcrSpan,
    SpeakerTurn,
    Video,
    ms_range,
)
from packages.core.db.repos.timeline_repo import bulk_upsert
from packages.core.domain import NormBox
from packages.core.ports import EmotionModel, ObjectDetector

logger = logging.getLogger(__name__)

DEFAULT_OCR_SUBTITLE_Y_MIN = 0.70
DEFAULT_OCR_SUBTITLE_MAX_HEIGHT = 0.25
DEFAULT_FACE_FPS = 2.0
DEFAULT_FACE_CLUSTER_DIST = 0.45
DEFAULT_TRACK_IOU_HIGH = 0.35
DEFAULT_TRACK_IOU_LOW = 0.20


@dataclass(frozen=True, slots=True)
class Stage3Result:
    """Summary counts from Stage 3 targeted perception."""

    video_id: UUID
    ocr_spans: int
    object_tracks: int
    face_tracks: int
    emotion_spans: int
    face_id_enabled: bool


class FaceDetectorEmbedder(Protocol):
    """Commercial-safe face detection + ArcFace-compatible embedding boundary."""

    async def detect_and_embed(
        self, frame: bytes | np.ndarray
    ) -> list[dict[str, Any]]: ...


class OCRRecognizerProtocol(Protocol):
    """Targeted OCR text recognition adapter."""

    async def recognize_boxes(
        self, frame: bytes | np.ndarray, boxes: Sequence[NormBox | dict[str, float]]
    ) -> list[dict[str, Any]]: ...


def _coerce_norm_box(raw: NormBox | dict[str, Any] | Sequence[float]) -> NormBox | None:
    if isinstance(raw, NormBox):
        return raw
    if isinstance(raw, dict):
        try:
            x1 = float(raw["x1"])
            y1 = float(raw["y1"])
            x2 = float(raw["x2"])
            y2 = float(raw["y2"])
        except (KeyError, TypeError, ValueError):
            return None
    elif isinstance(raw, (list, tuple)) and len(raw) >= 4:
        x1, y1, x2, y2 = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
    else:
        return None
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return NormBox(x1=x1, y1=y1, x2=x2, y2=y2)


def is_burned_in_subtitle_box(box: NormBox | dict[str, Any]) -> bool:
    """Flag wide lower-band OCR regions as burned-in subtitles."""
    nb = _coerce_norm_box(box)
    if nb is None:
        return False
    width = nb.x2 - nb.x1
    height = nb.y2 - nb.y1
    return (
        nb.y1 >= DEFAULT_OCR_SUBTITLE_Y_MIN
        and height <= DEFAULT_OCR_SUBTITLE_MAX_HEIGHT
        and width >= 0.12
    )


def _box_iou_dict(a: dict[str, float], b: dict[str, float]) -> float:
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (float(a["x2"]) - float(a["x1"])) * (float(a["y2"]) - float(a["y1"])))
    area_b = max(0.0, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class PaddleOCRRecAdapter:
    """PaddleOCR v5 / RapidOCR targeted crop & full-frame recognizer."""

    def __init__(
        self,
        *,
        lang: str = "en",
        backend: str = "auto",
        recognizer: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        self.lang = lang
        self.backend = backend
        self._recognizer = recognizer
        self._backend_used: str | None = "custom" if recognizer is not None else None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        if self.backend in {"auto", "paddleocr"}:
            try:
                import paddle  # type: ignore[import-not-found]
                import paddleocr  # type: ignore[import-not-found]

                use_gpu = bool(paddle.is_compiled_with_cuda())
                ocr_cls = paddleocr.PaddleOCR
                try:
                    engine = ocr_cls(
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=False,
                        lang=self.lang,
                    )
                except TypeError:
                    engine = ocr_cls(det=True, rec=True, use_gpu=use_gpu, lang=self.lang)
                self._recognizer = engine.predict if hasattr(engine, "predict") else engine.ocr
                self._backend_used = "paddleocr"
                return
            except Exception:
                if self.backend == "paddleocr":
                    raise
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        engine = RapidOCR()
        self._recognizer = lambda arr: engine(arr, use_det=True, use_cls=False, use_rec=True)
        self._backend_used = "rapidocr"

    def unload(self) -> None:
        self._recognizer = None
        gc.collect()

    def _recognize_sync(
        self, frame: bytes | np.ndarray, boxes: Sequence[NormBox | dict[str, float]]
    ) -> list[dict[str, Any]]:
        self.load()
        assert self._recognizer is not None
        rgb = _to_rgb_array(frame)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return []

        results: list[dict[str, Any]] = []
        norm_boxes = [b for b in (_coerce_norm_box(x) for x in boxes) if b is not None]

        # If target boxes exist, crop with small padding and run targeted recognition
        if norm_boxes:
            for nb in norm_boxes:
                pad_x = int(0.015 * w)
                pad_y = int(0.015 * h)
                px1 = max(0, int(nb.x1 * w) - pad_x)
                py1 = max(0, int(nb.y1 * h) - pad_y)
                px2 = min(w, int(nb.x2 * w) + pad_x)
                py2 = min(h, int(nb.y2 * h) + pad_y)
                if px2 <= px1 or py2 <= py1:
                    continue
                crop = rgb[py1:py2, px1:px2]
                raw = self._recognizer(crop)
                parsed = _parse_ocr_output(raw, box_override=nb.model_dump())
                results.extend(parsed)
        else:
            raw = self._recognizer(rgb)
            results.extend(_parse_ocr_output(raw, width=w, height=h))

        return results

    async def recognize_boxes(
        self, frame: bytes | np.ndarray, boxes: Sequence[NormBox | dict[str, float]]
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._recognize_sync, frame, boxes)


def _parse_ocr_output(
    raw: Any,
    *,
    width: int = 1,
    height: int = 1,
    box_override: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, tuple) and raw:
        raw = raw[0]
    if not raw or not isinstance(raw, list):
        return []

    items: list[dict[str, Any]] = []
    # RapidOCR format: [[poly, text, score], ...] or PaddleOCR v3 dict results
    for entry in raw:
        if isinstance(entry, dict) and "rec_texts" in entry:
            texts = entry.get("rec_texts") or []
            scores = entry.get("rec_scores") or []
            polys = entry.get("dt_polys") or []
            for idx, txt in enumerate(texts):
                clean = str(txt).strip()
                if not clean:
                    continue
                conf = float(scores[idx]) if idx < len(scores) else 0.85
                bbox = box_override
                if bbox is None and idx < len(polys) and width > 0 and height > 0:
                    pts = np.asarray(polys[idx], dtype=np.float64)
                    if pts.ndim >= 2 and pts.shape[-1] >= 2:
                        bbox = {
                            "x1": float(np.clip(pts[..., 0].min() / width, 0.0, 1.0)),
                            "y1": float(np.clip(pts[..., 1].min() / height, 0.0, 1.0)),
                            "x2": float(np.clip(pts[..., 0].max() / width, 0.0, 1.0)),
                            "y2": float(np.clip(pts[..., 1].max() / height, 0.0, 1.0)),
                        }
                if bbox:
                    items.append({"text": clean, "confidence": conf, "bbox": bbox})
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            poly = entry[0]
            txt_part = entry[1]
            if isinstance(txt_part, (list, tuple)):
                clean = str(txt_part[0]).strip()
                conf = float(txt_part[1]) if len(txt_part) > 1 else 0.85
            else:
                clean = str(txt_part).strip()
                conf = float(entry[2]) if len(entry) > 2 else 0.85
            if not clean:
                continue
            bbox = box_override
            if bbox is None and width > 0 and height > 0:
                pts = np.asarray(poly, dtype=np.float64)
                if pts.ndim >= 2 and pts.shape[-1] >= 2:
                    bbox = {
                        "x1": float(np.clip(pts[..., 0].min() / width, 0.0, 1.0)),
                        "y1": float(np.clip(pts[..., 1].min() / height, 0.0, 1.0)),
                        "x2": float(np.clip(pts[..., 0].max() / width, 0.0, 1.0)),
                        "y2": float(np.clip(pts[..., 1].max() / height, 0.0, 1.0)),
                    }
            if bbox:
                items.append({"text": clean, "confidence": conf, "bbox": bbox})

    if box_override is not None and len(items) > 1:
        merged_text = " ".join(i["text"] for i in items)
        avg_conf = sum(i["confidence"] for i in items) / len(items)
        return [{"text": merged_text, "confidence": avg_conf, "bbox": box_override}]
    return items


class RFDETRAdapter(ObjectDetector):
    """Commercial-safe RF-DETR object detector wrapper with lazy import & callable injection."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.35,
        detector_fn: Callable[[np.ndarray], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self._detector_fn = detector_fn
        self._model: Any = None

    def load(self) -> None:
        if self._detector_fn is not None or self._model is not None:
            return
        try:
            from rfdetr import RFDETRBase  # type: ignore[import-not-found]

            self._model = RFDETRBase()
        except ImportError:
            # Graceful no-op detector when optional rfdetr wheel is absent
            self._model = False

    def unload(self) -> None:
        self._model = None
        gc.collect()

    def _detect_sync(self, frame: bytes | np.ndarray) -> list[dict[str, Any]]:
        self.load()
        rgb = _to_rgb_array(frame)
        h, w = rgb.shape[:2]
        if self._detector_fn is not None:
            return self._detector_fn(rgb)
        if not self._model or h <= 0 or w <= 0:
            return []

        dets = self._model.predict(Image.fromarray(rgb, mode="RGB"), threshold=self.confidence_threshold)
        out: list[dict[str, Any]] = []
        xyxy = getattr(dets, "xyxy", [])
        confs = getattr(dets, "confidence", [])
        class_ids = getattr(dets, "class_id", [])
        class_names = getattr(self._model, "class_names", {}) or {}
        for idx in range(len(xyxy)):
            x1, y1, x2, y2 = [float(v) for v in xyxy[idx][:4]]
            score = float(confs[idx]) if idx < len(confs) else 0.5
            if score < self.confidence_threshold:
                continue
            cid = int(class_ids[idx]) if idx < len(class_ids) else -1
            label = str(class_names.get(cid, f"class_{cid}"))
            out.append(
                {
                    "label": label,
                    "confidence": score,
                    "bbox": {
                        "x1": max(0.0, min(1.0, x1 / w)),
                        "y1": max(0.0, min(1.0, y1 / h)),
                        "x2": max(0.0, min(1.0, x2 / w)),
                        "y2": max(0.0, min(1.0, y2 / h)),
                    },
                }
            )
        return out

    async def detect_objects(self, frame: bytes) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._detect_sync, frame)


@dataclass
class _ActiveTrack:
    track_idx: int
    label: str
    last_t_ms: int
    last_box: dict[str, float]
    trajectory: list[dict[str, Any]]
    scores: list[float]
    embeddings: list[list[float]]
    best_crop_score: float = -1.0
    best_frame_rgb: np.ndarray | None = None


def track_detections_bytetrack(
    detections_by_ts: Sequence[tuple[int, Sequence[dict[str, Any]], np.ndarray | None]],
    *,
    high_thresh: float = 0.50,
    low_thresh: float = 0.20,
    max_gap_ms: int = 2500,
) -> list[_ActiveTrack]:
    """Two-stage ByteTrack IoU tracker grouping frame detections into continuous tubelets."""
    active: list[_ActiveTrack] = []
    finished: list[_ActiveTrack] = []
    next_idx = 1

    for t_ms, raw_dets, frame_rgb in sorted(detections_by_ts, key=lambda x: x[0]):
        # Evict stale tracks
        still_active: list[_ActiveTrack] = []
        for tr in active:
            if (t_ms - tr.last_t_ms) > max_gap_ms:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        normalized: list[dict[str, Any]] = []
        for det in raw_dets:
            nb = _coerce_norm_box(det.get("bbox") or det.get("box") or {})
            if nb is None:
                continue
            score = float(det.get("confidence", det.get("score", 0.5)))
            if score < low_thresh:
                continue
            normalized.append(
                {
                    "label": str(det.get("label") or "object"),
                    "confidence": score,
                    "bbox": nb.model_dump(),
                    "embedding": det.get("embedding"),
                }
            )

        high_dets = [d for d in normalized if d["confidence"] >= high_thresh]
        low_dets = [d for d in normalized if d["confidence"] < high_thresh]
        matched_track_ids: set[int] = set()
        unmatched_high: list[dict[str, Any]] = []

        def _match_pass(
            dets: list[dict[str, Any]],
            iou_min: float,
            active_tracks: list[_ActiveTrack] = active,
            matched_ids: set[int] = matched_track_ids,
            ts_val: int = t_ms,
            rgb_val: np.ndarray | None = frame_rgb,
        ) -> list[dict[str, Any]]:
            rem: list[dict[str, Any]] = []
            for det in dets:
                best_tr: _ActiveTrack | None = None
                best_iou = iou_min
                for tr in active_tracks:
                    if tr.track_idx in matched_ids or tr.label != det["label"]:
                        continue
                    iou = _box_iou_dict(tr.last_box, det["bbox"])
                    if iou >= best_iou:
                        best_iou = iou
                        best_tr = tr
                if best_tr is not None:
                    matched_ids.add(best_tr.track_idx)
                    best_tr.last_t_ms = ts_val
                    best_tr.last_box = det["bbox"]
                    best_tr.trajectory.append(
                        {"t_ms": ts_val, "box": det["bbox"], "score": det["confidence"]}
                    )
                    best_tr.scores.append(det["confidence"])
                    if isinstance(det.get("embedding"), list):
                        best_tr.embeddings.append([float(x) for x in det["embedding"]])
                    if rgb_val is not None and det["confidence"] > best_tr.best_crop_score:
                        best_tr.best_crop_score = det["confidence"]
                        best_tr.best_frame_rgb = rgb_val
                else:
                    rem.append(det)
            return rem

        unmatched_high = _match_pass(high_dets, DEFAULT_TRACK_IOU_HIGH)
        _match_pass(low_dets, DEFAULT_TRACK_IOU_LOW)

        for det in unmatched_high:
            embs = [ [float(x) for x in det["embedding"]] ] if isinstance(det.get("embedding"), list) else []
            tr = _ActiveTrack(
                track_idx=next_idx,
                label=det["label"],
                last_t_ms=t_ms,
                last_box=det["bbox"],
                trajectory=[{"t_ms": t_ms, "box": det["bbox"], "score": det["confidence"]}],
                scores=[det["confidence"]],
                embeddings=embs,
                best_crop_score=det["confidence"],
                best_frame_rgb=frame_rgb,
            )
            next_idx += 1
            active.append(tr)

    finished.extend(active)
    return finished


def _encode_crop_webp(rgb: np.ndarray, box: dict[str, float]) -> bytes | None:
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return None
    x1 = max(0, min(w - 1, int(box["x1"] * w)))
    y1 = max(0, min(h - 1, int(box["y1"] * h)))
    x2 = max(x1 + 1, min(w, int(box["x2"] * w)))
    y2 = max(y1 + 1, min(h, int(box["y2"] * h)))
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    buf = io.BytesIO()
    Image.fromarray(crop, mode="RGB").save(buf, format="WEBP", quality=82)
    return buf.getvalue()


class AcousticEmotionAdapter(EmotionModel):
    """Commercial-safe speech emotion adapter using RMS energy + ZCR + optional ML hook."""

    def __init__(
        self,
        *,
        predictor: Callable[[bytes], dict[str, float]] | None = None,
    ) -> None:
        self._predictor = predictor

    async def predict_emotion(self, audio_bytes: bytes) -> dict[str, float]:
        if self._predictor is not None:
            return self._predictor(audio_bytes)
        if not audio_bytes:
            return {"neutral": 1.0}

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                sw = wf.getsampwidth()
        except (wave.Error, EOFError):
            frames = audio_bytes
            sw = 2

        if not frames:
            return {"neutral": 1.0}

        dtype = np.int16 if sw == 2 else np.int8
        usable_len = (len(frames) // np.dtype(dtype).itemsize) * np.dtype(dtype).itemsize
        if usable_len == 0:
            return {"neutral": 1.0}
        pcm = np.frombuffer(frames[:usable_len], dtype=dtype).astype(np.float32)
        if dtype == np.int16:
            pcm /= 32768.0
        else:
            pcm /= 128.0

        rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
        zcr = float(np.mean(np.abs(np.diff(np.signbit(pcm))))) if pcm.size > 1 else 0.0

        # Interpretable acoustic prosody scores normalized to sum to 1.0
        raw_scores = {
            "excited": max(0.05, min(1.0, rms * 2.8 + zcr * 0.4)),
            "angry": max(0.04, min(1.0, rms * 3.0 if rms > 0.22 and zcr > 0.14 else rms * 0.8)),
            "sad": max(0.04, min(1.0, (0.18 - min(rms, 0.18)) * 2.5)),
            "happy": max(0.05, min(1.0, rms * 1.6 + (0.20 if 0.06 <= zcr <= 0.16 else 0.04))),
            "neutral": 0.35 if rms < 0.20 else 0.18,
        }
        total = sum(raw_scores.values()) or 1.0
        return {k: round(v / total, 4) for k, v in raw_scores.items()}


def _decode_frames_for_timestamps_sync(
    proxy_path: Path, timestamps_ms: Sequence[int]
) -> dict[int, np.ndarray]:
    if not timestamps_ms:
        return {}
    import av

    targets = sorted({max(0, int(t)) for t in timestamps_ms})
    frames_out: dict[int, np.ndarray] = {}
    with av.open(str(proxy_path)) as container:
        if not container.streams.video:
            return {}
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        target_idx = 0
        for idx, frame in enumerate(container.decode(stream)):
            if frame.pts is not None and stream.time_base is not None:
                pts_ms = max(0, round(float(frame.pts * stream.time_base) * 1000))
            else:
                pts_ms = round(idx * 1000.0 / max(1e-3, fps))

            while target_idx < len(targets) and abs(pts_ms - targets[target_idx]) <= 400:
                frames_out[targets[target_idx]] = frame.to_ndarray(format="rgb24")
                target_idx += 1
            while target_idx < len(targets) and pts_ms > targets[target_idx] + 400:
                target_idx += 1
            if target_idx >= len(targets):
                break
    return frames_out


def _slice_wav_bytes_sync(wav_path: Path, start_ms: int, end_ms: int) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()
        s_frame = max(0, min(total_frames, int(start_ms * sr / 1000)))
        e_frame = max(s_frame, min(total_frames, int(end_ms * sr / 1000)))
        wf.setpos(s_frame)
        pcm = wf.readframes(e_frame - s_frame)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wf:
        out_wf.setnchannels(n_channels)
        out_wf.setsampwidth(sw)
        out_wf.setframerate(sr)
        out_wf.writeframes(pcm)
    return out_buf.getvalue()


def _cluster_face_embeddings(tracks: list[_ActiveTrack]) -> dict[int, str]:
    embs: list[np.ndarray] = []
    idx_map: list[int] = []
    for i, tr in enumerate(tracks):
        if tr.embeddings:
            mean_v = np.mean(np.asarray(tr.embeddings, dtype=np.float32), axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-12:
                embs.append(mean_v / norm)
                idx_map.append(i)

    labels: dict[int, str] = {}
    if len(embs) >= 2:
        mat = np.stack(embs, axis=0)
        clust = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=DEFAULT_FACE_CLUSTER_DIST,
        )
        raw_labels = clust.fit_predict(mat)
        for pos, cid in enumerate(raw_labels.tolist()):
            labels[idx_map[pos]] = f"face_cluster_{int(cid):03d}"
    elif len(embs) == 1:
        labels[idx_map[0]] = "face_cluster_000"

    for i, tr in enumerate(tracks):
        if i not in labels:
            labels[i] = f"face_cluster_{tr.track_idx:03d}"
    return labels


async def run_stage3_perception(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    *,
    ocr_recognizer: OCRRecognizerProtocol | None = None,
    object_detector: ObjectDetector | None = None,
    face_detector: FaceDetectorEmbedder | None = None,
    emotion_model: EmotionModel | None = None,
) -> Stage3Result:
    """Execute Stage 3 targeted perception (OCR, RF-DETR+ByteTrack, opt-in Face, Speech Emotion)."""
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")
    library = await session.get(Library, video.library_id)
    face_enabled = bool(library.face_id_enabled) if library is not None else False

    events = list(
        (
            await session.scalars(
                select(Event)
                .where(Event.video_id == video_id, Event.is_idle.is_(False))
                .order_by(Event.event_idx.asc())
            )
        ).all()
    )
    turns = list(
        (
            await session.scalars(
                select(SpeakerTurn).where(SpeakerTurn.video_id == video_id)
            )
        ).all()
    )
    s1a_chunks = list(
        (
            await session.scalars(
                select(ChunkState)
                .where(ChunkState.video_id == video_id, ChunkState.stage == "s1a_visual")
                .order_by(ChunkState.chunk_idx.asc())
            )
        ).all()
    )

    # Gather OCR boxes from s1a visual_signals per timestamp
    ocr_boxes_by_ts: dict[int, list[dict[str, float]]] = {}
    for ch in s1a_chunks:
        key = f"videos/{video_id}/chunks/{ch.chunk_idx}/visual_signals.json"
        try:
            sig = json.loads((await object_store.get_object(key)).decode("utf-8"))
        except FileNotFoundError:
            continue
        ts_list = sig.get("timestamps_ms") or []
        bx_list = sig.get("ocr_boxes") or []
        for idx, ts_ms in enumerate(ts_list):
            if idx < len(bx_list) and bx_list[idx]:
                ocr_boxes_by_ts[int(ts_ms)] = list(bx_list[idx])

    rec_adapter = ocr_recognizer or PaddleOCRRecAdapter()
    det_adapter = object_detector or RFDETRAdapter()
    emo_adapter = emotion_model or AcousticEmotionAdapter()

    # Load event keyframes once keyed by object_store key
    keyframe_bytes: dict[str, bytes] = {}
    for ev in events:
        for kf_key in ev.keyframe_keys or []:
            if kf_key not in keyframe_bytes:
                try:
                    keyframe_bytes[kf_key] = await object_store.get_object(kf_key)
                except FileNotFoundError:
                    continue

    # 1) Targeted OCR recognition on changed boxes + event keyframes
    ocr_rows: list[dict[str, Any]] = []
    seen_ocr_keys: set[tuple[int, str, str]] = set()
    decoded_ocr_frames: dict[int, np.ndarray] = {}

    changed_ts = sorted(ocr_boxes_by_ts.keys())
    if changed_ts and video.proxy_key and hasattr(object_store, "get_file"):
        with tempfile.TemporaryDirectory(prefix=f"s3_ocr_{video_id}_") as tmp_dir:
            local_proxy = Path(tmp_dir) / "proxy.mp4"
            try:
                await object_store.get_file(video.proxy_key, local_proxy)
                decoded_ocr_frames = await asyncio.to_thread(
                    _decode_frames_for_timestamps_sync, local_proxy, changed_ts
                )
            except FileNotFoundError:
                decoded_ocr_frames = {}

    for ts_ms in changed_ts:
        frame_rgb = decoded_ocr_frames.get(ts_ms)
        if frame_rgb is None:
            continue
        rec_items = await rec_adapter.recognize_boxes(frame_rgb, ocr_boxes_by_ts[ts_ms])
        for item in rec_items:
            text_val = str(item.get("text") or "").strip()
            if not text_val:
                continue
            bbox = item.get("bbox")
            kind = "subtitle" if bbox and is_burned_in_subtitle_box(bbox) else "scene_text"
            dedup_key = (ts_ms // 1000, kind, text_val.lower())
            if dedup_key in seen_ocr_keys:
                continue
            seen_ocr_keys.add(dedup_key)
            ocr_rows.append(
                {
                    "video_id": video_id,
                    "span": ms_range(ts_ms, ts_ms + 1000),
                    "kind": kind,
                    "text": text_val,
                    "bbox": bbox,
                    "confidence": float(item.get("confidence", 0.85)),
                    "chunk_idx": 0,
                }
            )

    # Also inspect event keyframes for any captions/text not caught by 1fps OCR boxes
    for ev in events:
        s_ms = int(ev.span.lower or 0)
        e_ms = max(s_ms + 1, int(ev.span.upper or 1))
        for kf_key in (ev.keyframe_keys or [])[:2]:
            raw_bytes = keyframe_bytes.get(kf_key)
            if not raw_bytes:
                continue
            rec_items = await rec_adapter.recognize_boxes(raw_bytes, [])
            for item in rec_items:
                text_val = str(item.get("text") or "").strip()
                if not text_val:
                    continue
                bbox = item.get("bbox")
                kind = "subtitle" if bbox and is_burned_in_subtitle_box(bbox) else "scene_text"
                dedup_key = (s_ms // 1000, kind, text_val.lower())
                if dedup_key in seen_ocr_keys:
                    continue
                seen_ocr_keys.add(dedup_key)
                ocr_rows.append(
                    {
                        "video_id": video_id,
                        "span": ms_range(s_ms, e_ms),
                        "kind": kind,
                        "text": text_val,
                        "bbox": bbox,
                        "confidence": float(item.get("confidence", 0.85)),
                        "keyframe_key": kf_key,
                        "chunk_idx": 0,
                    }
                )

    # 2) RF-DETR + ByteTrack on active keyframes
    dets_by_ts: list[tuple[int, Sequence[dict[str, Any]], np.ndarray | None]] = []
    people_spans: list[tuple[int, int]] = [
        (int(t.span.lower or 0), int(t.span.upper or 0)) for t in turns
    ]
    for ev in events:
        s_ms = int(ev.span.lower or 0)
        e_ms = max(s_ms + 1, int(ev.span.upper or 1))
        kfs = [k for k in (ev.keyframe_keys or []) if k in keyframe_bytes]
        if not kfs:
            continue
        step = max(1, (e_ms - s_ms) // max(1, len(kfs)))
        for idx, kf_key in enumerate(kfs):
            raw_bytes = keyframe_bytes[kf_key]
            rgb = _to_rgb_array(raw_bytes)
            dets = await det_adapter.detect_objects(raw_bytes)
            ts_ms = min(e_ms - 1, s_ms + idx * step)
            dets_by_ts.append((ts_ms, dets, rgb))
            if any(str(d.get("label", "")).lower() == "person" for d in dets):
                people_spans.append((s_ms, e_ms))

    obj_tracks = track_detections_bytetrack(dets_by_ts)
    object_rows: list[dict[str, Any]] = []
    for tr in obj_tracks:
        t_start = min(int(pt["t_ms"]) for pt in tr.trajectory)
        t_end = max(int(pt["t_ms"]) + 1000 for pt in tr.trajectory)
        crop_key: str | None = None
        if tr.best_frame_rgb is not None:
            crop_bytes = _encode_crop_webp(tr.best_frame_rgb, tr.last_box)
            if crop_bytes:
                crop_key = f"videos/{video_id}/crops/obj_{tr.track_idx:05d}.webp"
                await object_store.put_object(crop_key, crop_bytes, content_type="image/webp")
        traj_payload = list(tr.trajectory)
        if crop_key and traj_payload:
            traj_payload[0] = {**traj_payload[0], "crop_key": crop_key}
        object_rows.append(
            {
                "video_id": video_id,
                "span": ms_range(t_start, max(t_start + 1, t_end)),
                "track_idx": tr.track_idx,
                "label": tr.label,
                "representative_box": tr.last_box,
                "trajectory": traj_payload,
                "confidence": float(sum(tr.scores) / max(1, len(tr.scores))),
                "chunk_idx": 0,
            }
        )

    # 3) Opt-in Face Tracking (2 fps inside people events)
    face_rows: list[dict[str, Any]] = []
    if face_enabled and face_detector is not None and people_spans:
        step_ms = round(1000.0 / DEFAULT_FACE_FPS)
        face_ts: list[int] = []
        for s_ms, e_ms in people_spans:
            cur = s_ms
            while cur < e_ms:
                face_ts.append(cur)
                cur += step_ms
        face_ts = sorted(set(face_ts))

        decoded_face_frames: dict[int, np.ndarray] = {}
        if face_ts and video.proxy_key:
            with tempfile.TemporaryDirectory(prefix=f"s3_face_{video_id}_") as tmp_dir:
                local_proxy = Path(tmp_dir) / "proxy.mp4"
                try:
                    await object_store.get_file(video.proxy_key, local_proxy)
                    decoded_face_frames = await asyncio.to_thread(
                        _decode_frames_for_timestamps_sync, local_proxy, face_ts
                    )
                except FileNotFoundError:
                    decoded_face_frames = {}

        face_dets_by_ts: list[tuple[int, Sequence[dict[str, Any]], np.ndarray | None]] = []
        for ts_ms in face_ts:
            face_rgb = decoded_face_frames.get(ts_ms)
            if face_rgb is None:
                continue
            f_dets = await face_detector.detect_and_embed(face_rgb)
            for item in f_dets:
                item.setdefault("label", "face")
            face_dets_by_ts.append((ts_ms, f_dets, face_rgb))

        face_tracks = track_detections_bytetrack(face_dets_by_ts, max_gap_ms=1500)
        cluster_map = _cluster_face_embeddings(face_tracks)
        for i, tr in enumerate(face_tracks):
            t_start = min(int(pt["t_ms"]) for pt in tr.trajectory)
            t_end = max(int(pt["t_ms"]) + step_ms for pt in tr.trajectory)
            thumb_key: str | None = None
            emb_ref: str | None = None
            if tr.best_frame_rgb is not None:
                crop_bytes = _encode_crop_webp(tr.best_frame_rgb, tr.last_box)
                if crop_bytes:
                    thumb_key = f"videos/{video_id}/faces/face_{tr.track_idx:05d}.webp"
                    await object_store.put_object(thumb_key, crop_bytes, content_type="image/webp")
            if tr.embeddings:
                arr = np.mean(np.asarray(tr.embeddings, dtype=np.float32), axis=0)
                norm = float(np.linalg.norm(arr))
                mean_v = (arr / norm).astype(np.float32) if norm > 1e-12 else arr.astype(np.float32)
                buf = io.BytesIO()
                np.save(buf, mean_v, allow_pickle=False)
                emb_ref = f"videos/{video_id}/faces/face_{tr.track_idx:05d}.npy"
                await object_store.put_object(
                    emb_ref, buf.getvalue(), content_type="application/octet-stream"
                )
            face_rows.append(
                {
                    "video_id": video_id,
                    "span": ms_range(t_start, max(t_start + 1, t_end)),
                    "track_idx": tr.track_idx,
                    "face_cluster_id": cluster_map[i],
                    "representative_box": tr.last_box,
                    "trajectory": tr.trajectory,
                    "thumbnail_key": thumb_key,
                    "embedding_ref": emb_ref,
                    "confidence": float(sum(tr.scores) / max(1, len(tr.scores))),
                    "chunk_idx": 0,
                }
            )

    # 4) Speech emotion per SpeakerTurn
    emotion_rows: list[dict[str, Any]] = []
    if turns and video.wav_key:
        with tempfile.TemporaryDirectory(prefix=f"s3_emo_{video_id}_") as tmp_dir:
            local_wav: Path | None = Path(tmp_dir) / "audio.wav"
            try:
                assert local_wav is not None
                await object_store.get_file(video.wav_key, local_wav)
            except FileNotFoundError:
                local_wav = None

            for turn in turns:
                s_ms = int(turn.span.lower or 0)
                e_ms = max(s_ms + 1, int(turn.span.upper or 1))
                audio_slice = (
                    await asyncio.to_thread(_slice_wav_bytes_sync, local_wav, s_ms, e_ms)
                    if local_wav is not None and local_wav.is_file()
                    else b""
                )
                scores = await emo_adapter.predict_emotion(audio_slice)
                if not scores:
                    scores = {"neutral": 1.0}
                top_emotion, top_conf = max(scores.items(), key=lambda kv: kv[1])
                emotion_rows.append(
                    {
                        "video_id": video_id,
                        "span": ms_range(s_ms, e_ms),
                        "emotion": str(top_emotion),
                        "modality": "audio",
                        "scores": {str(k): float(v) for k, v in scores.items()},
                        "confidence": float(top_conf),
                        "speaker_cluster_id": turn.speaker_cluster_id,
                        "chunk_idx": turn.chunk_idx or 0,
                    }
                )
    elif turns:
        for turn in turns:
            s_ms = int(turn.span.lower or 0)
            e_ms = max(s_ms + 1, int(turn.span.upper or 1))
            scores = await emo_adapter.predict_emotion(b"")
            top_emotion, top_conf = max(scores.items(), key=lambda kv: kv[1]) if scores else ("neutral", 1.0)
            emotion_rows.append(
                {
                    "video_id": video_id,
                    "span": ms_range(s_ms, e_ms),
                    "emotion": str(top_emotion),
                    "modality": "audio",
                    "scores": {str(k): float(v) for k, v in (scores or {"neutral": 1.0}).items()},
                    "confidence": float(top_conf),
                    "speaker_cluster_id": turn.speaker_cluster_id,
                    "chunk_idx": turn.chunk_idx or 0,
                }
            )

    # Persist idempotently for video_id
    await session.execute(delete(OcrSpan).where(OcrSpan.video_id == video_id))
    await session.execute(delete(ObjectTrack).where(ObjectTrack.video_id == video_id))
    await session.execute(delete(FaceTrack).where(FaceTrack.video_id == video_id))
    await session.execute(delete(EmotionSpan).where(EmotionSpan.video_id == video_id))

    if ocr_rows:
        await bulk_upsert(session, OcrSpan, ocr_rows)
    if object_rows:
        await bulk_upsert(session, ObjectTrack, object_rows)
    if face_rows:
        await bulk_upsert(session, FaceTrack, face_rows)
    if emotion_rows:
        await bulk_upsert(session, EmotionSpan, emotion_rows)

    session.add(
        ModelRun(
            library_id=video.library_id,
            video_id=video.id,
            chunk_idx=0,
            stage="s3_perception",
            model_name="paddleocr_v5+rf_detr+bytetrack",
            status="success",
            metrics={
                "ocr_spans": len(ocr_rows),
                "object_tracks": len(object_rows),
                "face_tracks": len(face_rows),
                "emotion_spans": len(emotion_rows),
                "face_id_enabled": face_enabled,
            },
        )
    )
    await session.flush()

    return Stage3Result(
        video_id=video_id,
        ocr_spans=len(ocr_rows),
        object_tracks=len(object_rows),
        face_tracks=len(face_rows),
        emotion_spans=len(emotion_rows),
        face_id_enabled=face_enabled,
    )


__all__ = [
    "AcousticEmotionAdapter",
    "FaceDetectorEmbedder",
    "OCRRecognizerProtocol",
    "PaddleOCRRecAdapter",
    "RFDETRAdapter",
    "Stage3Result",
    "is_burned_in_subtitle_box",
    "run_stage3_perception",
    "track_detections_bytetrack",
]
