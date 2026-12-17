from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import and_, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import OutboxEvent, StageRun


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def enqueue_stage_run(
    session: AsyncSession,
    *,
    video_id: UUID,
    stage: str,
    chunk_id: UUID | None = None,
    priority: int = 100,
    manifest_hash: str | None = None,
    max_attempts: int = 5,
) -> StageRun:
    """Idempotently enqueue a stage run for a video or chunk."""
    cond = (
        StageRun.chunk_id.is_(None) if chunk_id is None else StageRun.chunk_id == chunk_id
    )
    existing = await session.scalar(
        select(StageRun).where(
            StageRun.video_id == video_id,
            cond,
            StageRun.stage == stage,
        )
    )
    if existing is not None:
        return existing

    run = StageRun(
        video_id=video_id,
        chunk_id=chunk_id,
        stage=stage,
        status="pending",
        priority=priority,
        manifest_hash=manifest_hash,
        max_attempts=max_attempts,
    )
    session.add(run)
    await session.flush()
    return run


async def claim_next_stage_run(
    session: AsyncSession,
    *,
    worker_id: str,
    stages: Sequence[str] | None = None,
    lease_seconds: int = 120,
) -> StageRun | None:
    """Claim the highest-priority ready stage run using FOR UPDATE SKIP LOCKED."""
    now = _utcnow()
    stmt = (
        select(StageRun)
        .where(
            StageRun.status == "pending",
            or_(StageRun.next_retry_at.is_(None), StageRun.next_retry_at <= now),
        )
        .order_by(StageRun.priority.asc(), StageRun.created_at.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if stages:
        stmt = stmt.where(StageRun.stage.in_(list(stages)))

    run = await session.scalar(stmt)
    if run is None:
        return None

    run.status = "leased"
    run.attempt += 1
    run.lease_owner = worker_id
    run.heartbeat_at = now
    run.lease_expires_at = now + timedelta(seconds=lease_seconds)
    await session.flush()
    return run


async def heartbeat_stage_run(
    session: AsyncSession,
    *,
    run_id: UUID,
    worker_id: str,
    lease_seconds: int = 120,
) -> bool:
    """Extend lease on an active stage run owned by worker_id."""
    now = _utcnow()
    res = await session.execute(
        update(StageRun)
        .where(
            StageRun.id == run_id,
            StageRun.status == "leased",
            StageRun.lease_owner == worker_id,
        )
        .values(
            heartbeat_at=now,
            lease_expires_at=now + timedelta(seconds=lease_seconds),
            updated_at=now,
        )
    )
    return (res.rowcount or 0) > 0


async def complete_stage_run(
    session: AsyncSession,
    *,
    run_id: UUID,
    worker_id: str,
    result_json: dict[str, Any] | None = None,
    outbox_event_type: str | None = None,
    outbox_payload: dict[str, Any] | None = None,
) -> bool:
    """Atomically mark stage run done and emit an outbox event."""
    now = _utcnow()
    run = await session.scalar(
        select(StageRun).where(
            StageRun.id == run_id,
            StageRun.status == "leased",
            StageRun.lease_owner == worker_id,
        )
    )
    if run is None:
        return False

    run.status = "done"
    run.lease_owner = None
    run.lease_expires_at = None
    run.error_message = None
    if result_json is not None:
        run.result_json = result_json
    run.updated_at = now

    if outbox_event_type:
        session.add(
            OutboxEvent(
                aggregate_type="stage_run",
                aggregate_id=run.id,
                event_type=outbox_event_type,
                payload=outbox_payload or {"video_id": str(run.video_id), "stage": run.stage},
            )
        )
    await session.flush()
    return True


async def fail_stage_run(
    session: AsyncSession,
    *,
    run_id: UUID,
    worker_id: str,
    error_message: str,
    base_backoff_s: int = 5,
) -> str:
    """Record a failure and schedule bounded exponential retry or dead-letter."""
    now = _utcnow()
    run = await session.scalar(
        select(StageRun).where(
            StageRun.id == run_id,
            StageRun.status == "leased",
            StageRun.lease_owner == worker_id,
        )
    )
    if run is None:
        return "missing"

    run.lease_owner = None
    run.lease_expires_at = None
    run.error_message = error_message[:4000]
    run.updated_at = now

    if run.attempt >= run.max_attempts:
        run.status = "dead_letter"
        run.next_retry_at = None
    else:
        delay = min(300, base_backoff_s * (2 ** max(0, run.attempt - 1)))
        run.status = "pending"
        run.next_retry_at = now + timedelta(seconds=delay)

    await session.flush()
    return run.status


async def reap_expired_leases(session: AsyncSession, *, now: datetime | None = None) -> int:
    """Reclaim leased runs whose worker died or timed out."""
    cutoff = now or _utcnow()
    expired = (
        await session.scalars(
            select(StageRun).where(
                and_(
                    StageRun.status == "leased",
                    StageRun.lease_expires_at.is_not(None),
                    StageRun.lease_expires_at < cutoff,
                )
            )
        )
    ).all()

    reclaimed = 0
    for run in expired:
        run.lease_owner = None
        run.lease_expires_at = None
        run.updated_at = cutoff
        if run.attempt >= run.max_attempts:
            run.status = "dead_letter"
            run.error_message = "Lease expired and max attempts reached"
        else:
            run.status = "pending"
            run.next_retry_at = cutoff
        reclaimed += 1

    if reclaimed:
        await session.flush()
    return reclaimed


async def pause_video_jobs(session: AsyncSession, video_id: UUID) -> int:
    res = await session.execute(
        update(StageRun)
        .where(StageRun.video_id == video_id, StageRun.status == "pending")
        .values(status="paused", updated_at=_utcnow())
    )
    return res.rowcount or 0


async def resume_video_jobs(session: AsyncSession, video_id: UUID) -> int:
    res = await session.execute(
        update(StageRun)
        .where(StageRun.video_id == video_id, StageRun.status == "paused")
        .values(status="pending", next_retry_at=None, updated_at=_utcnow())
    )
    return res.rowcount or 0


async def cancel_video_jobs(session: AsyncSession, video_id: UUID) -> int:
    res = await session.execute(
        update(StageRun)
        .where(
            StageRun.video_id == video_id,
            StageRun.status.in_(["pending", "paused", "leased"]),
        )
        .values(status="cancelled", lease_owner=None, lease_expires_at=None, updated_at=_utcnow())
    )
    return res.rowcount or 0
