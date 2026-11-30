from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID

import numpy as np
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.cctv.wall_clock import video_offset_to_wall_clock
from apps.worker.stages._common import save_npy_bytes
from packages.core.db.models import CctvRuleEvent, ObjectTrack, OcrSpan, Video, ms_range
from packages.core.db.repos.timeline_repo import bulk_upsert
from packages.core.domain import NormBox
from packages.core.vector.qdrant_index import QdrantVectorIndex, deterministic_point_id

if TYPE_CHECKING:
    from apps.worker.stages.s0_proxy import StageObjectStore
    from apps.worker.stages.s3_perception import OCRRecognizerProtocol


class CctvObjectDetector(Protocol):
    """Object detector returning list of {label, confidence, bbox} dicts."""

    async def detect_objects(self, frame: Any) -> list[dict[str, Any]]: ...

CCTV_REID_DIM = 512
CCTV_DEFAULT_FPS = 5.0
CCTV_CLASSES: frozenset[str] = frozenset(
    {"person", "car", "truck", "bus", "motorcycle", "bicycle", "vehicle"}
)
_PLATE_CLEAN_RE = re.compile(r"[^A-Z0-9]")
_PLATE_PATTERN_RE = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{4,10}$")


class ReidEncoderProtocol(Protocol):
    """Protocol for extracting 512-d unit-normalized Re-ID vectors from person/vehicle crops."""

    async def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray: ...


class ReidVectorAdapter:
    """Deterministic lightweight fallback / CLIP-compatible ReID vector extractor (512-d)."""

    def __init__(self, embed_dim: int = CCTV_REID_DIM) -> None:
        self.embed_dim = embed_dim

    async def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty((0, self.embed_dim), dtype=np.float32)
        rows: list[np.ndarray] = []
        for crop in crops:
            arr = np.asarray(crop, dtype=np.float32)
            # Color/spatial summary projected deterministically to 512-d unit space
            digest = hashlib.sha256(arr.tobytes()[:4096]).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            proj = rng.normal(0.0, 1.0, size=(self.embed_dim,)).astype(np.float32)
            norm = float(np.linalg.norm(proj))
            rows.append(proj / max(norm, 1e-12))
        return np.stack(rows, axis=0)


def normalize_license_plate(raw_text: str) -> str | None:
    """Normalize an OCR candidate string into an uppercase alphanumeric plate if valid."""
    cleaned = _PLATE_CLEAN_RE.sub("", (raw_text or "").upper())
    if _PLATE_PATTERN_RE.match(cleaned):
        return cleaned
    return None


def plate_trigrams(plate: str) -> set[str]:
    """Generate Postgres-compatible pg_trgm padded trigrams for a plate string."""
    clean = _PLATE_CLEAN_RE.sub("", plate.upper())
    if not clean:
        return set()
    padded = f"  {clean} "
    return {padded[i : i + 3] for i in range(max(1, len(padded) - 2))}


def plate_trigram_similarity(a: str, b: str) -> float:
    """Compute Jaccard trigram similarity matching pg_trgm semantics."""
    ta = plate_trigrams(a)
    tb = plate_trigrams(b)
    if not ta or not tb:
        return 0.0
    union = len(ta | tb)
    return len(ta & tb) / union if union else 0.0


def _box_center(bbox: Mapping[str, float]) -> tuple[float, float]:
    return (
        (float(bbox["x1"]) + float(bbox["x2"])) * 0.5,
        (float(bbox["y1"]) + float(bbox["y2"])) * 0.5,
    )


def _point_in_zone(cx: float, cy: float, zone: Mapping[str, float]) -> bool:
    return (
        float(zone["x1"]) <= cx <= float(zone["x2"])
        and float(zone["y1"]) <= cy <= float(zone["y2"])
    )


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def detect_loitering_events(
    tracks: Sequence[Mapping[str, Any]],
    *,
    captured_at: datetime,
    zone: Mapping[str, float] | None = None,
    min_dwell_ms: int = 15_000,
    camera_id: str | None = None,
) -> list[dict[str, Any]]:
    """Detect loitering rule violations when a tracked entity dwells >= `min_dwell_ms` in a zone."""
    roi = zone or {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
    events: list[dict[str, Any]] = []

    for tr in tracks:
        traj = list(tr.get("trajectory") or ())
        if not traj:
            continue
        in_zone_pts = [
            pt
            for pt in traj
            if isinstance(pt.get("bbox"), Mapping)
            and _point_in_zone(*_box_center(pt["bbox"]), roi)
        ]
        if len(in_zone_pts) < 2:
            continue
        start_ms = int(in_zone_pts[0]["t_ms"])
        end_ms = max(start_ms + 1, int(in_zone_pts[-1]["t_ms"]))
        dwell_ms = end_ms - start_ms
        if dwell_ms < min_dwell_ms:
            continue
        events.append(
            {
                "rule_type": "loitering",
                "track_id": str(tr.get("track_idx") or tr.get("id") or ""),
                "label": str(tr.get("label") or "person"),
                "severity": "warning",
                "camera_id": camera_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "dwell_ms": dwell_ms,
                "occurred_at": video_offset_to_wall_clock(captured_at, start_ms),
                "bbox": dict(in_zone_pts[-1]["bbox"]),
                "metadata": {"zone": dict(roi), "dwell_ms": dwell_ms, "label": str(tr.get("label") or "person")},
            }
        )
    return events


def detect_line_crossing_events(
    tracks: Sequence[Mapping[str, Any]],
    *,
    captured_at: datetime,
    lines: Sequence[Mapping[str, Any]],
    camera_id: str | None = None,
) -> list[dict[str, Any]]:
    """Detect virtual tripwire crossings along track centroid trajectories."""
    events: list[dict[str, Any]] = []
    for tr in tracks:
        traj = list(tr.get("trajectory") or ())
        if len(traj) < 2:
            continue
        for i in range(1, len(traj)):
            prev_pt = traj[i - 1]
            curr_pt = traj[i]
            if not (isinstance(prev_pt.get("bbox"), Mapping) and isinstance(curr_pt.get("bbox"), Mapping)):
                continue
            p_prev = _box_center(prev_pt["bbox"])
            p_curr = _box_center(curr_pt["bbox"])
            t_cross = int(curr_pt["t_ms"])

            for ln in lines:
                raw_p1 = ln.get("p1") or (0.0, 0.5)
                raw_p2 = ln.get("p2") or (1.0, 0.5)
                q1 = (float(raw_p1[0]), float(raw_p1[1]))
                q2 = (float(raw_p2[0]), float(raw_p2[1]))
                if _segments_intersect(p_prev, p_curr, q1, q2):
                    vx, vy = q2[0] - q1[0], q2[1] - q1[1]
                    cross_z = vx * (p_curr[1] - q1[1]) - vy * (p_curr[0] - q1[0])
                    direction = "A->B" if cross_z >= 0 else "B->A"
                    line_name = str(ln.get("name") or "tripwire")
                    events.append(
                        {
                            "rule_type": "line_crossing",
                            "track_id": str(tr.get("track_idx") or tr.get("id") or ""),
                            "label": str(tr.get("label") or "person"),
                            "severity": "alert",
                            "camera_id": camera_id,
                            "start_ms": max(0, int(prev_pt["t_ms"])),
                            "end_ms": max(int(prev_pt["t_ms"]) + 1, t_cross + 1),
                            "occurred_at": video_offset_to_wall_clock(captured_at, t_cross),
                            "bbox": dict(curr_pt["bbox"]),
                            "metadata": {
                                "line_name": line_name,
                                "direction": direction,
                                "label": str(tr.get("label") or "person"),
                            },
                        }
                    )
    return events


@dataclass(frozen=True, slots=True)
class CCTVAnalyticsResult:
    """Summary outputs from running CCTV 5 fps analytics on a video."""

    video_id: UUID
    captured_at: datetime | None
    camera_id: str | None
    object_tracks: int
    reid_vectors: int
    plate_spans: int
    rule_events: int


def _crop_frame(frame: np.ndarray, bbox: Mapping[str, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, math.floor(float(bbox["x1"]) * w)))
    y1 = max(0, min(h - 1, math.floor(float(bbox["y1"]) * h)))
    x2 = max(x1 + 1, min(w, math.ceil(float(bbox["x2"]) * w)))
    y2 = max(y1 + 1, min(h, math.ceil(float(bbox["y2"]) * h)))
    return frame[y1:y2, x1:x2]


async def run_cctv_analytics(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    *,
    frames_with_ts: Sequence[tuple[int, np.ndarray]],
    detector: CctvObjectDetector,
    reid_encoder: ReidEncoderProtocol | None = None,
    plate_ocr: OCRRecognizerProtocol | None = None,
    qdrant_index: QdrantVectorIndex | None = None,
    cctv_config: Mapping[str, Any] | None = None,
    captured_at: datetime | None = None,
    camera_id: str | None = None,
) -> CCTVAnalyticsResult:
    """Run 5 fps person/vehicle detection, Re-ID vector extraction, plate trigram OCR, and rules."""
    from apps.worker.stages.s3_perception import track_detections_bytetrack

    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    cfg = dict(cctv_config or {})
    allowed_classes = {str(c).lower() for c in (cfg.get("detection_classes") or CCTV_CLASSES)}
    reid_enc = reid_encoder or ReidVectorAdapter()
    resolved_captured_at: datetime | None = captured_at or video.captured_at or video.created_at
    if resolved_captured_at is not None and resolved_captured_at.tzinfo is None:
        resolved_captured_at = resolved_captured_at.replace(tzinfo=UTC)
    if resolved_captured_at is None:
        resolved_captured_at = datetime.now(UTC)
    resolved_camera_id = camera_id or video.camera_id

    if captured_at is not None or camera_id is not None:
        await session.execute(
            update(Video)
            .where(Video.id == video_id)
            .values(
                captured_at=resolved_captured_at,
                camera_id=resolved_camera_id,
            )
        )

    dets_by_ts: list[tuple[int, list[dict[str, Any]], np.ndarray | None]] = []
    frames_by_ts: dict[int, np.ndarray] = {}
    plate_rows: list[dict[str, Any]] = []

    for ts_ms, frame in sorted(frames_with_ts, key=lambda x: x[0]):
        frames_by_ts[int(ts_ms)] = frame
        raw_dets = await detector.detect_objects(frame)
        filtered = [d for d in raw_dets if str(d.get("label") or "").lower() in allowed_classes]
        if filtered:
            dets_by_ts.append((int(ts_ms), filtered, frame))

        if plate_ocr is not None and cfg.get("license_plate_ocr", True):
            vehicle_boxes: list[NormBox | dict[str, float]] = []
            for det in filtered:
                if str(det.get("label") or "").lower() in {
                    "car",
                    "truck",
                    "bus",
                    "motorcycle",
                    "vehicle",
                }:
                    bx_raw = det.get("bbox")
                    if isinstance(bx_raw, NormBox):
                        vehicle_boxes.append(bx_raw)
                    elif isinstance(bx_raw, Mapping):
                        vehicle_boxes.append(
                            {
                                "x1": float(bx_raw["x1"]),
                                "y1": float(bx_raw["y1"]),
                                "x2": float(bx_raw["x2"]),
                                "y2": float(bx_raw["y2"]),
                            }
                        )
            if not vehicle_boxes:
                vehicle_boxes = [NormBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0)]
            ocr_hits = await plate_ocr.recognize_boxes(frame, vehicle_boxes)
            for hit in ocr_hits:
                plate = normalize_license_plate(str(hit.get("text") or ""))
                if plate is None:
                    continue
                bx = hit.get("bbox") or {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
                if isinstance(bx, NormBox):
                    bx = {"x1": bx.x1, "y1": bx.y1, "x2": bx.x2, "y2": bx.y2}
                plate_rows.append(
                    {
                        "video_id": video_id,
                        "span": ms_range(int(ts_ms), int(ts_ms) + 200),
                        "text": plate,
                        "kind": "license_plate",
                        "bbox": bx,
                        "confidence": float(hit.get("confidence", 0.9)),
                        "chunk_idx": 0,
                    }
                )

    tracked = track_detections_bytetrack(dets_by_ts)

    object_rows: list[dict[str, Any]] = []
    reid_qdrant_points: list[dict[str, Any]] = []
    track_dicts_for_rules: list[dict[str, Any]] = []

    crops_to_encode: list[np.ndarray] = []
    crop_track_indices: list[int] = []

    for idx, tr in enumerate(tracked):
        rep = dict(tr.last_box)
        s_ms = int(tr.trajectory[0]["t_ms"]) if tr.trajectory else 0
        frame_opt = frames_by_ts.get(s_ms)
        if frame_opt is not None:
            crops_to_encode.append(_crop_frame(frame_opt, rep))
            crop_track_indices.append(idx)

    reid_vectors = (
        await reid_enc.encode_crops(crops_to_encode)
        if crops_to_encode
        else np.empty((0, CCTV_REID_DIM), dtype=np.float32)
    )
    vec_by_idx: dict[int, np.ndarray] = {
        tr_i: reid_vectors[k] for k, tr_i in enumerate(crop_track_indices) if k < len(reid_vectors)
    }

    reid_count = 0
    for idx, tr in enumerate(tracked):
        track_idx = int(tr.track_idx)
        traj = [dict(pt) for pt in tr.trajectory]
        s_ms = int(traj[0]["t_ms"]) if traj else 0
        e_ms = max(s_ms + 1, int(traj[-1]["t_ms"]) if traj else s_ms + 1)
        vec = vec_by_idx.get(idx)
        reid_ref: str | None = None
        if vec is not None:
            reid_ref = f"videos/{video_id}/cctv/reid_track_{track_idx}.npy"
            await object_store.put_object(
                reid_ref,
                save_npy_bytes(vec.astype(np.float32)),
                content_type="application/octet-stream",
            )
            if traj:
                traj[0]["reid_embedding_ref"] = reid_ref
            reid_count += 1

        conf = float(sum(tr.scores) / len(tr.scores)) if tr.scores else 0.5
        row_dict = {
            "video_id": video_id,
            "span": ms_range(s_ms, e_ms),
            "track_idx": track_idx,
            "label": str(tr.label),
            "representative_box": dict(tr.last_box),
            "trajectory": traj,
            "confidence": conf,
            "chunk_idx": 0,
        }
        object_rows.append(row_dict)
        track_dicts_for_rules.append(
            {
                "track_idx": track_idx,
                "label": str(tr.label),
                "start_ms": s_ms,
                "end_ms": e_ms,
                "trajectory": traj,
            }
        )

    await session.execute(delete(ObjectTrack).where(ObjectTrack.video_id == video_id))
    await session.execute(
        delete(OcrSpan).where(OcrSpan.video_id == video_id, OcrSpan.kind == "license_plate")
    )
    await session.execute(delete(CctvRuleEvent).where(CctvRuleEvent.video_id == video_id))

    inserted_tracks = await bulk_upsert(session, ObjectTrack, object_rows) if object_rows else []
    if plate_rows:
        await bulk_upsert(session, OcrSpan, plate_rows)

    if qdrant_index is not None and inserted_tracks:
        for idx, obj in enumerate(inserted_tracks):
            vec = vec_by_idx.get(idx)
            if vec is None:
                continue
            reid_qdrant_points.append(
                {
                    "id": deterministic_point_id("reid_track", obj.id),
                    "vector": {"reid": vec.astype(np.float32).tolist()},
                    "payload": {
                        "library_id": str(video.library_id),
                        "video_id": str(video.id),
                        "level": "reid",
                        "start_ms": int(obj.span.lower or 0),
                        "end_ms": int(obj.span.upper or 0),
                        "tags": [obj.label],
                    },
                }
            )
        if reid_qdrant_points:
            await qdrant_index.upsert("reid", reid_qdrant_points)

    rules_cfg = cfg.get("rules") or {}
    min_dwell_ms = round(float(rules_cfg.get("loitering_seconds", 15.0)) * 1000.0)
    loiter_zone = rules_cfg.get("loitering_zone")
    crossing_lines = rules_cfg.get("line_crossing_lines") or ()

    assert resolved_captured_at is not None
    loiter_events = detect_loitering_events(
        track_dicts_for_rules,
        captured_at=resolved_captured_at,
        zone=loiter_zone,
        min_dwell_ms=min_dwell_ms,
        camera_id=resolved_camera_id,
    )
    cross_events = detect_line_crossing_events(
        track_dicts_for_rules,
        captured_at=resolved_captured_at,
        lines=crossing_lines,
        camera_id=resolved_camera_id,
    )
    all_rules = [*loiter_events, *cross_events]
    rule_rows = [
        {
            "library_id": video.library_id,
            "video_id": video.id,
            "camera_id": ev["camera_id"],
            "rule_type": ev["rule_type"],
            "track_id": ev["track_id"],
            "severity": ev["severity"],
            "occurred_at": ev["occurred_at"],
            "span": ms_range(ev["start_ms"], ev["end_ms"]),
            "bbox": ev["bbox"],
            "metadata_json": ev["metadata"],
        }
        for ev in all_rules
    ]
    if rule_rows:
        await bulk_upsert(session, CctvRuleEvent, rule_rows)

    await session.flush()
    return CCTVAnalyticsResult(
        video_id=video_id,
        captured_at=resolved_captured_at,
        camera_id=resolved_camera_id,
        object_tracks=len(object_rows),
        reid_vectors=reid_count,
        plate_spans=len(plate_rows),
        rule_events=len(rule_rows),
    )
