from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from packages.core.domain import NormBox

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrackedObservation:
    """Single frame-level bounding box observation for a tracked person or object."""

    track_id: str
    frame_ms: int
    label: str
    box: NormBox
    confidence: float = 1.0
    face_embedding: list[float] | None = None


class PersonFaceTracker(Protocol):
    async def track_frames(
        self,
        frames: Sequence[Image.Image],
        frame_pts_ms: Sequence[int],
        *,
        classes: Sequence[str] | None = None,
    ) -> list[TrackedObservation]: ...


class YoloInsightFaceTracker:
    """YOLO + ByteTrack continuous tracking with optional InsightFace ArcFace embeddings."""

    def __init__(
        self,
        *,
        yolo_model: str = "yolov8n.pt",
        enable_faces: bool = True,
        conf_threshold: float = 0.35,
    ) -> None:
        self.yolo_model_name = yolo_model
        self.enable_faces = enable_faces
        self.conf_threshold = conf_threshold
        self._yolo: Any = None
        self._face_app: Any = None
        self._lock = asyncio.Lock()

    def _ensure_models_sync(self) -> tuple[Any, Any]:
        if self._yolo is None:
            from ultralytics import YOLO

            self._yolo = YOLO(self.yolo_model_name)
        if self.enable_faces and self._face_app is None:
            try:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name="buffalo_l")
                app.prepare(ctx_id=0, det_size=(640, 640))
                self._face_app = app
            except Exception as exc:
                logger.debug("InsightFace unavailable (%s); continuing with ByteTrack only", exc)
                self._face_app = False
        return self._yolo, self._face_app

    def _track_sync(
        self,
        frames: Sequence[Image.Image],
        frame_pts_ms: Sequence[int],
        classes: Sequence[str] | None,
    ) -> list[TrackedObservation]:
        yolo, face_app = self._ensure_models_sync()
        allowed = set(classes) if classes else {"person"}
        observations: list[TrackedObservation] = []

        for img, ts_ms in zip(frames, frame_pts_ms, strict=True):
            rgb = np.asarray(img.convert("RGB"))
            h, w = rgb.shape[:2]
            if w == 0 or h == 0:
                continue
            results = yolo.track(rgb, persist=True, tracker="bytetrack.yaml", conf=self.conf_threshold, verbose=False)
            if not results:
                continue
            boxes = results[0].boxes
            if boxes is None or boxes.xyxy is None:
                continue

            names = results[0].names or {}
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy))
            clss = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros(len(xyxy), dtype=int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(len(xyxy))

            face_crops: list[tuple[np.ndarray, list[float]]] = []
            if face_app and face_app is not False:
                try:
                    for f in face_app.get(rgb[:, :, ::-1]):
                        if getattr(f, "normed_embedding", None) is not None:
                            face_crops.append((f.bbox, f.normed_embedding.astype(np.float32).tolist()))
                except Exception:
                    pass

            for idx, coords in enumerate(xyxy):
                label = str(names.get(int(clss[idx]), "person"))
                if label not in allowed:
                    continue
                x1 = max(0.0, min(1.0, float(coords[0]) / w))
                y1 = max(0.0, min(1.0, float(coords[1]) / h))
                x2 = max(0.0, min(1.0, float(coords[2]) / w))
                y2 = max(0.0, min(1.0, float(coords[3]) / h))
                if x2 <= x1 or y2 <= y1:
                    continue

                emb: list[float] | None = None
                if label == "person" and face_crops:
                    for fbox, femb in face_crops:
                        fx = (float(fbox[0]) + float(fbox[2])) * 0.5 / w
                        fy = (float(fbox[1]) + float(fbox[3])) * 0.5 / h
                        if x1 <= fx <= x2 and y1 <= fy <= y2:
                            emb = femb
                            break

                observations.append(
                    TrackedObservation(
                        track_id=f"trk_{int(ids[idx])}",
                        frame_ms=int(ts_ms),
                        label=label,
                        box=NormBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        confidence=float(confs[idx]),
                        face_embedding=emb,
                    )
                )
        return observations

    async def track_frames(
        self,
        frames: Sequence[Image.Image],
        frame_pts_ms: Sequence[int],
        *,
        classes: Sequence[str] | None = None,
    ) -> list[TrackedObservation]:
        if not frames:
            return []
        async with self._lock:
            return await asyncio.to_thread(self._track_sync, frames, frame_pts_ms, classes)


def cluster_track_embeddings(
    track_embeddings: dict[str, list[float]],
    *,
    cosine_threshold: float = 0.55,
) -> dict[str, int]:
    """Greedy cosine clustering assigning each track_id to an integer cluster index."""
    clusters: list[tuple[int, np.ndarray]] = []
    mapping: dict[str, int] = {}
    for track_id, raw_emb in track_embeddings.items():
        vec = np.asarray(raw_emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            continue
        vec = vec / norm

        best_cid = -1
        best_sim = cosine_threshold
        for cid, centroid in clusters:
            sim = float(np.dot(vec, centroid))
            if sim >= best_sim:
                best_sim = sim
                best_cid = cid
        if best_cid >= 0:
            mapping[track_id] = best_cid
        else:
            cid = len(clusters)
            clusters.append((cid, vec))
            mapping[track_id] = cid
    return mapping
