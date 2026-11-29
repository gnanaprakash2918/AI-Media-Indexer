from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import ChunkState


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Specification for enqueuing a chunk_state work item."""

    chunk_idx: int
    stage: str
    stage_version: str = "1"
    priority: int = 0
    start_ms: int | None = None
    end_ms: int | None = None
    max_retries: int = 3


def _normalize_chunk_row(
    video_id: UUID, item: ChunkSpec | Mapping[str, Any]
) -> dict[str, Any]:
    if isinstance(item, ChunkSpec):
        return {
            "video_id": video_id,
            "chunk_idx": item.chunk_idx,
            "stage": item.stage,
            "stage_version": item.stage_version,
            "priority": item.priority,
            "start_ms": item.start_ms,
            "end_ms": item.end_ms,
            "max_retries": item.max_retries,
            "status": "pending",
        }
    return {
        "video_id": video_id,
        "chunk_idx": int(item["chunk_idx"]),
        "stage": str(item["stage"]),
        "stage_version": str(item.get("stage_version", "1")),
        "priority": int(item.get("priority", 0)),
        "start_ms": item.get("start_ms"),
        "end_ms": item.get("end_ms"),
        "max_retries": int(item.get("max_retries", 3)),
        "status": str(item.get("status", "pending")),
    }


async def enqueue_chunks(
    session: AsyncSession,
    video_id: UUID,
    chunks: Sequence[ChunkSpec | Mapping[str, Any]],
) -> list[ChunkState]:
    """Insert pending chunk work items idempotently without overwriting existing states."""
    if not chunks:
        return []
    values = [_normalize_chunk_row(video_id, item) for item in chunks]
    stmt = (
        pg_insert(ChunkState)
        .values(values)
        .on_conflict_do_nothing(
            index_elements=["video_id", "chunk_idx", "stage", "stage_version"]
        )
        .returning(ChunkState)
    )
    result = await session.scalars(stmt)
    return list(result.all())


async def claim_batch(
    session: AsyncSession,
    stage: str,
    stage_version: str = "1",
    limit: int = 10,
    *,
    worker_id: str | None = None,
) -> list[ChunkState]:
    """Claim up to `limit` pending chunks for a stage using FOR UPDATE SKIP LOCKED."""
    if limit <= 0:
        return []

    candidate_ids = (
        select(ChunkState.id)
        .where(
            ChunkState.stage == stage,
            ChunkState.stage_version == stage_version,
            ChunkState.status == "pending",
        )
        .order_by(ChunkState.priority.desc(), ChunkState.created_at.asc())
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    claimed_ids = list((await session.scalars(candidate_ids)).all())
    if not claimed_ids:
        return []

    now = datetime.now(UTC)
    stmt = (
        update(ChunkState)
        .where(ChunkState.id.in_(claimed_ids))
        .values(
            status="running",
            worker_id=worker_id,
            claimed_at=now,
            updated_at=now,
        )
        .returning(ChunkState)
    )
    rows = list((await session.scalars(stmt.execution_options(populate_existing=True))).all())
    by_id = {row.id: row for row in rows}
    return [by_id[cid] for cid in claimed_ids if cid in by_id]


async def mark_done(session: AsyncSession, chunk_id: UUID) -> ChunkState | None:
    """Mark a claimed chunk as completed."""
    stmt = (
        update(ChunkState)
        .where(ChunkState.id == chunk_id)
        .values(status="done", error=None, updated_at=func.now())
        .returning(ChunkState)
    )
    return await session.scalar(stmt.execution_options(populate_existing=True))


async def mark_failed(
    session: AsyncSession,
    chunk_id: UUID,
    error: str,
    *,
    retry: bool = True,
) -> ChunkState | None:
    """Increment retry count and either re-queue as pending or mark permanently failed."""
    chunk = await session.get(ChunkState, chunk_id)
    if chunk is None:
        return None
    next_retries = chunk.retries + 1
    next_status = "pending" if retry and next_retries < chunk.max_retries else "failed"
    stmt = (
        update(ChunkState)
        .where(ChunkState.id == chunk_id)
        .values(
            retries=next_retries,
            status=next_status,
            error=error,
            worker_id=None,
            claimed_at=None,
            updated_at=func.now(),
        )
        .returning(ChunkState)
    )
    return await session.scalar(stmt.execution_options(populate_existing=True))


async def release_chunks(session: AsyncSession, chunk_ids: Sequence[UUID]) -> int:
    """Return interrupted running chunks to pending status without incrementing retries."""
    if not chunk_ids:
        return 0
    stmt = (
        update(ChunkState)
        .where(ChunkState.id.in_(list(chunk_ids)), ChunkState.status == "running")
        .values(status="pending", worker_id=None, claimed_at=None, updated_at=func.now())
        .returning(ChunkState.id)
    )
    return len(list((await session.scalars(stmt)).all()))


async def requeue_running(
    session: AsyncSession,
    *,
    stale_after_seconds: float | None = None,
    worker_id: str | None = None,
) -> int:
    """Reset orphaned running chunks back to pending on worker startup."""
    conditions = [ChunkState.status == "running"]
    if worker_id is not None:
        conditions.append(ChunkState.worker_id == worker_id)
    if stale_after_seconds is not None:
        cutoff = datetime.now(UTC) - timedelta(seconds=stale_after_seconds)
        conditions.append(ChunkState.claimed_at <= cutoff)
    stmt = (
        update(ChunkState)
        .where(*conditions)
        .values(status="pending", worker_id=None, claimed_at=None, updated_at=func.now())
        .returning(ChunkState.id)
    )
    return len(list((await session.scalars(stmt)).all()))


class ChunkRepository:
    """Repository facade for chunk_state queue operations."""

    async def enqueue_chunks(
        self,
        session: AsyncSession,
        video_id: UUID,
        chunks: Sequence[ChunkSpec | Mapping[str, Any]],
    ) -> list[ChunkState]:
        return await enqueue_chunks(session, video_id, chunks)

    async def claim_batch(
        self,
        session: AsyncSession,
        stage: str,
        stage_version: str = "1",
        limit: int = 10,
        *,
        worker_id: str | None = None,
    ) -> list[ChunkState]:
        return await claim_batch(
            session, stage, stage_version, limit, worker_id=worker_id
        )

    async def mark_done(self, session: AsyncSession, chunk_id: UUID) -> ChunkState | None:
        return await mark_done(session, chunk_id)

    async def mark_failed(
        self,
        session: AsyncSession,
        chunk_id: UUID,
        error: str,
        *,
        retry: bool = True,
    ) -> ChunkState | None:
        return await mark_failed(session, chunk_id, error, retry=retry)

    async def release_chunks(
        self, session: AsyncSession, chunk_ids: Sequence[UUID]
    ) -> int:
        return await release_chunks(session, chunk_ids)

    async def requeue_running(
        self,
        session: AsyncSession,
        *,
        stale_after_seconds: float | None = None,
        worker_id: str | None = None,
    ) -> int:
        return await requeue_running(
            session, stale_after_seconds=stale_after_seconds, worker_id=worker_id
        )


__all__ = [
    "ChunkRepository",
    "ChunkSpec",
    "claim_batch",
    "enqueue_chunks",
    "mark_done",
    "mark_failed",
    "release_chunks",
    "requeue_running",
]
