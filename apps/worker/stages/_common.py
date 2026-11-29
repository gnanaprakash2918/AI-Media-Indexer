from __future__ import annotations

import io
from collections.abc import Collection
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
    inserted = await enqueue_chunks(
        session,
        video_id,
        [
            ChunkSpec(
                chunk_idx=0,
                stage="s2_events",
                stage_version=resolved_version,
                start_ms=0,
                end_ms=video.duration_ms,
            )
        ],
    )
    return len(inserted) > 0


__all__ = [
    "chunk_ownership_window",
    "load_npy_bytes",
    "maybe_enqueue_stage2",
    "save_npy_bytes",
]
