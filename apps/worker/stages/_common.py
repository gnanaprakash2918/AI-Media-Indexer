from __future__ import annotations

import io
import json
from collections.abc import Collection, Sequence
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import ChunkState, Video
from packages.core.db.repos.chunk_repo import ChunkSpec, enqueue_chunks


def save_npy_bytes(arr: np.ndarray) -> bytes:
    """Serialize a numpy array into .npy bytes without pickle."""
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def load_npy_bytes(data: bytes) -> np.ndarray:
    """Deserialize .npy bytes into a numpy array without pickle."""
    buf = io.BytesIO(data)
    return np.load(buf, allow_pickle=False)


def spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Return True when two half-open millisecond spans [start, end) overlap."""
    return min(a_end, b_end) > max(a_start, b_start)


def segment_frame_indices(
    ts_arr: np.ndarray, start_ms: int, end_ms: int
) -> np.ndarray:
    """Return indices of 1 fps timestamps within [start_ms, end_ms), or nearest midpoint."""
    if ts_arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    idx = np.where((ts_arr >= start_ms) & (ts_arr < end_ms))[0]
    if idx.size == 0:
        mid = (start_ms + end_ms) // 2
        idx = np.asarray([int(np.argmin(np.abs(ts_arr - mid)))], dtype=np.int64)
    return idx


def mean_unit_vector(unit_vectors: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute L2-normalized mean of unit vectors at the given row indices."""
    if unit_vectors.shape[0] == 0 or indices.size == 0:
        return np.zeros((1,), dtype=np.float32)
    mean_v = unit_vectors[indices].mean(axis=0)
    norm = float(np.linalg.norm(mean_v))
    return (
        (mean_v / norm).astype(np.float32)
        if norm > 1e-12
        else mean_v.astype(np.float32)
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


async def load_stitched_visual_signals(
    object_store: Any,
    video_id: UUID,
    s1a_chunks: Sequence[ChunkState],
    duration_ms: int,
    overlap_ms: int,
) -> tuple[list[int], np.ndarray, list[float], list[list[dict[str, float]]]]:
    """Stitch chunk-level 1 fps SigLIP vectors and visual signals into video timeline order."""
    by_timestamp: dict[int, tuple[np.ndarray, float, list[dict[str, float]]]] = {}
    ordered_chunks = sorted(s1a_chunks, key=lambda c: c.chunk_idx)

    for chunk in ordered_chunks:
        prefix = f"videos/{video_id}/chunks/{chunk.chunk_idx}"
        vecs = load_npy_bytes(await object_store.get_object(f"{prefix}/frames_1fps.npy"))
        sig_raw = await object_store.get_object(f"{prefix}/visual_signals.json")
        sig = json.loads(sig_raw.decode("utf-8"))

        ts_list = sig.get("timestamps_ms") or []
        motions = sig.get("motion_energy") or []
        boxes = sig.get("ocr_boxes") or []

        c_start = chunk.start_ms if chunk.start_ms is not None else 0
        c_end = chunk.end_ms if chunk.end_ms is not None else duration_ms
        owned_start, owned_end = chunk_ownership_window(
            c_start, c_end, duration_ms, chunk.chunk_idx, overlap_ms
        )

        for i, ts_ms in enumerate(ts_list):
            t_int = int(ts_ms)
            vec = vecs[i] if i < len(vecs) else np.zeros((1152,), dtype=np.float16)
            mot = float(motions[i]) if i < len(motions) else 0.0
            bx = list(boxes[i]) if i < len(boxes) else []
            if t_int not in by_timestamp or (owned_start <= t_int < owned_end):
                by_timestamp[t_int] = (vec, mot, bx)

    if not by_timestamp:
        return [], np.empty((0, 1152), dtype=np.float16), [], []

    sorted_ts = sorted(by_timestamp.keys())
    vectors = np.stack([by_timestamp[t][0] for t in sorted_ts], axis=0)
    motion_energy = [by_timestamp[t][1] for t in sorted_ts]
    ocr_boxes = [by_timestamp[t][2] for t in sorted_ts]
    return sorted_ts, vectors, motion_energy, ocr_boxes


def chunk_ownership_window(
    chunk_start_ms: int,
    chunk_end_ms: int,
    duration_ms: int,
    chunk_idx: int,
    overlap_ms: int,
) -> tuple[int, int]:
    """Return [owned_start_ms, owned_end_ms) excluding half-overlap regions shared with neighbors."""
    half = max(0, overlap_ms // 2)
    owned_start = chunk_start_ms if chunk_idx == 0 else min(chunk_end_ms, chunk_start_ms + half)
    if duration_ms > 0 and chunk_end_ms < duration_ms:
        owned_end = max(owned_start, chunk_end_ms - half)
    else:
        owned_end = max(owned_start, chunk_end_ms)
    return owned_start, owned_end


async def maybe_enqueue_stage2(
    session: AsyncSession,
    video_id: UUID,
    *,
    stage_version: str = "1",
    completing_chunk_ids: Collection[UUID] = (),
) -> bool:
    """Enqueue s2_events iff all s1a_visual and s1b_audio chunks for video_id are done."""
    video = await session.get(Video, video_id)
    if video is None:
        return False

    completing = set(completing_chunk_ids)
    stmt = select(ChunkState).where(
        ChunkState.video_id == video_id,
        ChunkState.stage.in_(("s1a_visual", "s1b_audio")),
    )
    chunks = list((await session.scalars(stmt)).all())

    s1a = [c for c in chunks if c.stage == "s1a_visual"]
    s1b = [c for c in chunks if c.stage == "s1b_audio"]

    if not s1a:
        return False
    if not all(c.status == "done" or c.id in completing for c in s1a):
        return False

    has_audio = bool((video.modality_flags or {}).get("has_audio", False))
    if s1b:
        if not all(c.status == "done" or c.id in completing for c in s1b):
            return False
    elif has_audio:
        return False

    resolved_version = stage_version or "1"
    inherited_priority = max((int(c.priority) for c in chunks), default=0)
    inserted = await enqueue_chunks(
        session,
        video_id,
        [
            ChunkSpec(
                chunk_idx=0,
                stage="s2_events",
                stage_version=resolved_version,
                priority=inherited_priority,
                start_ms=0,
                end_ms=video.duration_ms,
            )
        ],
    )
    return len(inserted) > 0


async def load_stitched_audio_clap(
    object_store: Any,
    video_id: UUID,
    s1b_chunks: Sequence[ChunkState],
    duration_ms: int,
    overlap_ms: int,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Stitch chunk-level CLAP window embeddings into video timeline order."""
    by_window: dict[tuple[int, int], np.ndarray] = {}
    ordered_chunks = sorted(s1b_chunks, key=lambda c: c.chunk_idx)

    for chunk in ordered_chunks:
        prefix = f"videos/{video_id}/chunks/{chunk.chunk_idx}"
        vecs = load_npy_bytes(await object_store.get_object(f"{prefix}/audio_clap.npy"))
        sig_raw = await object_store.get_object(f"{prefix}/audio_signals.json")
        sig = json.loads(sig_raw.decode("utf-8"))
        spans = sig.get("window_spans_ms") or []

        c_start = chunk.start_ms if chunk.start_ms is not None else 0
        c_end = chunk.end_ms if chunk.end_ms is not None else duration_ms
        owned_start, owned_end = chunk_ownership_window(
            c_start, c_end, duration_ms, chunk.chunk_idx, overlap_ms
        )

        for i, span_pair in enumerate(spans):
            if len(span_pair) < 2 or i >= len(vecs):
                continue
            ws, we = int(span_pair[0]), int(span_pair[1])
            mid = (ws + we) // 2
            key = (ws, we)
            if key not in by_window or (owned_start <= mid < owned_end):
                by_window[key] = vecs[i]

    if not by_window:
        return [], np.empty((0, 512), dtype=np.float16)

    sorted_spans = sorted(by_window.keys())
    vectors = np.stack([by_window[sp] for sp in sorted_spans], axis=0)
    return sorted_spans, vectors


async def enqueue_stage4_vlm(
    session: AsyncSession,
    video_id: UUID,
    *,
    stage_version: str = "1",
    priority: int = 0,
) -> bool:
    """Idempotently enqueue an s4_vlm work item for `video_id`."""
    video = await session.get(Video, video_id)
    if video is None:
        return False
    inserted = await enqueue_chunks(
        session,
        video_id,
        [
            ChunkSpec(
                chunk_idx=0,
                stage="s4_vlm",
                stage_version=stage_version or "1",
                priority=priority,
                start_ms=0,
                end_ms=video.duration_ms,
            )
        ],
    )
    return len(inserted) > 0


async def enqueue_stage6_index(
    session: AsyncSession,
    video_id: UUID,
    *,
    stage_version: str = "1",
    priority: int = 0,
) -> bool:
    """Idempotently enqueue an s6_index work item for `video_id`."""
    video = await session.get(Video, video_id)
    if video is None:
        return False
    inserted = await enqueue_chunks(
        session,
        video_id,
        [
            ChunkSpec(
                chunk_idx=0,
                stage="s6_index",
                stage_version=stage_version or "1",
                priority=priority,
                start_ms=0,
                end_ms=video.duration_ms,
            )
        ],
    )
    return len(inserted) > 0


__all__ = [
    "chunk_ownership_window",
    "cosine_similarity",
    "enqueue_stage4_vlm",
    "enqueue_stage6_index",
    "load_npy_bytes",
    "load_stitched_audio_clap",
    "load_stitched_visual_signals",
    "maybe_enqueue_stage2",
    "mean_unit_vector",
    "save_npy_bytes",
    "segment_frame_indices",
    "spans_overlap",
]
