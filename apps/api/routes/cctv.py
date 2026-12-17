from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_db_factory
from apps.worker.cctv import prune_expired_cctv
from packages.core.db import CCTVRuleEvent, session_scope

router = APIRouter(prefix="/cctv", tags=["cctv"])


@router.get("/videos/{video_id}/events")
async def get_cctv_events(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    rule_type: str | None = None,
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        stmt = (
            select(CCTVRuleEvent)
            .where(CCTVRuleEvent.video_id == video_id)
            .order_by(CCTVRuleEvent.start_ms.asc())
        )
        if rule_type:
            stmt = stmt.where(CCTVRuleEvent.rule_type == rule_type)
        events = (await session.scalars(stmt)).all()
        return {
            "video_id": str(video_id),
            "events": [
                {
                    "id": str(ev.id),
                    "camera_id": ev.camera_id,
                    "rule_type": ev.rule_type,
                    "track_id": ev.track_id,
                    "start_ms": ev.start_ms,
                    "end_ms": ev.end_ms,
                    "wall_clock_start": ev.wall_clock_start.isoformat() if ev.wall_clock_start else None,
                    "wall_clock_end": ev.wall_clock_end.isoformat() if ev.wall_clock_end else None,
                    "confidence": ev.confidence,
                    "metadata": ev.metadata_json,
                }
                for ev in events
            ],
        }


@router.post("/prune")
async def trigger_cctv_prune(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    retention_days: Annotated[int, Query(ge=1, le=3650)] = 30,
) -> dict[str, int]:
    async with session_scope(db_factory) as session:
        deleted = await prune_expired_cctv(session, retention_days=retention_days)
        return {"deleted": deleted}
