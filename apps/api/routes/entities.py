from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_db_factory
from packages.core.db import Entity, EntityTrack, SpeakerTurn, TranscriptSegment, session_scope
from packages.core.domain import NamedEntityBox, NormBox

router = APIRouter(tags=["entities"])


class NameEntityRequest(BaseModel):
    name: str = Field(min_length=1, max_length=256)
    color: str = Field(default="#ef4444", pattern=r"^#[0-9a-fA-F]{6}$")


class MergeEntitiesRequest(BaseModel):
    target_entity_id: uuid.UUID
    source_entity_ids: list[uuid.UUID] = Field(min_length=1)


class LinkSpeakerRequest(BaseModel):
    video_id: uuid.UUID
    speaker_id: str
    entity_id: uuid.UUID


class EntityOut(BaseModel):
    id: uuid.UUID
    name: str
    entity_type: str
    color: str
    is_named: bool
    track_points: int = 0


@router.get("/entities", response_model=list[EntityOut])
async def list_entities(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    named_only: bool = False,
) -> list[EntityOut]:
    async with session_scope(db_factory) as session:
        stmt = (
            select(Entity, func.count(EntityTrack.id))
            .outerjoin(EntityTrack, EntityTrack.entity_id == Entity.id)
            .group_by(Entity.id)
            .order_by(Entity.is_named.desc(), Entity.name.asc())
        )
        if named_only:
            stmt = stmt.where(Entity.is_named.is_(True))
        rows = (await session.execute(stmt)).all()
        return [
            EntityOut(
                id=ent.id,
                name=ent.name,
                entity_type=ent.entity_type,
                color=ent.color,
                is_named=ent.is_named,
                track_points=int(cnt or 0),
            )
            for ent, cnt in rows
        ]


@router.get("/videos/{video_id}/entities", response_model=list[EntityOut])
async def list_video_entities(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> list[EntityOut]:
    async with session_scope(db_factory) as session:
        stmt = (
            select(Entity, func.count(EntityTrack.id))
            .join(EntityTrack, EntityTrack.entity_id == Entity.id)
            .where(EntityTrack.video_id == video_id)
            .group_by(Entity.id)
            .order_by(Entity.is_named.desc(), func.count(EntityTrack.id).desc())
        )
        rows = (await session.execute(stmt)).all()
        return [
            EntityOut(
                id=ent.id,
                name=ent.name,
                entity_type=ent.entity_type,
                color=ent.color,
                is_named=ent.is_named,
                track_points=int(cnt or 0),
            )
            for ent, cnt in rows
        ]


@router.post("/entities/{entity_id}/name", response_model=EntityOut)
async def name_entity(
    entity_id: uuid.UUID,
    body: NameEntityRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> EntityOut:
    """Assign a human name and bounding-box highlight color (default #ef4444 red) to a tracked entity."""
    async with session_scope(db_factory) as session:
        ent = await session.scalar(select(Entity).where(Entity.id == entity_id))
        if ent is None:
            raise HTTPException(status_code=404, detail="Entity not found")
        ent.name = body.name.strip()
        ent.color = body.color
        ent.is_named = True
        await session.flush()
        cnt = await session.scalar(
            select(func.count(EntityTrack.id)).where(EntityTrack.entity_id == entity_id)
        )
        return EntityOut(
            id=ent.id,
            name=ent.name,
            entity_type=ent.entity_type,
            color=ent.color,
            is_named=ent.is_named,
            track_points=int(cnt or 0),
        )


@router.post("/entities/merge")
async def merge_entities(
    body: MergeEntitiesRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        target = await session.scalar(select(Entity).where(Entity.id == body.target_entity_id))
        if target is None:
            raise HTTPException(status_code=404, detail="Target entity not found")
        src_ids = [sid for sid in body.source_entity_ids if sid != body.target_entity_id]
        if not src_ids:
            return {"merged": 0}
        await session.execute(
            update(EntityTrack)
            .where(EntityTrack.entity_id.in_(src_ids))
            .values(entity_id=body.target_entity_id)
        )
        await session.execute(
            update(SpeakerTurn)
            .where(SpeakerTurn.entity_id.in_(src_ids))
            .values(entity_id=body.target_entity_id)
        )
        await session.execute(delete(Entity).where(Entity.id.in_(src_ids)))
        return {"merged": len(src_ids), "target_entity_id": str(body.target_entity_id)}


@router.post("/entities/link-speaker")
async def link_speaker_to_entity(
    body: LinkSpeakerRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    """Bind a diarized speaker_id in a video to a named Entity."""
    async with session_scope(db_factory) as session:
        ent = await session.scalar(select(Entity).where(Entity.id == body.entity_id))
        if ent is None:
            raise HTTPException(status_code=404, detail="Entity not found")
        res = await session.execute(
            update(SpeakerTurn)
            .where(SpeakerTurn.video_id == body.video_id, SpeakerTurn.speaker_id == body.speaker_id)
            .values(entity_id=body.entity_id)
        )
        return {"updated_turns": res.rowcount or 0, "speaker_name": ent.name}


@router.get("/videos/{video_id}/overlays")
async def get_video_overlays(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    start_ms: Annotated[int | None, Query(ge=0)] = None,
    end_ms: Annotated[int | None, Query(gt=0)] = None,
    entity_name: str | None = None,
    named_only: bool = False,
) -> dict[str, Any]:
    """Return frame-level normalized bounding boxes (with red highlight for tracked entities)."""
    async with session_scope(db_factory) as session:
        stmt = (
            select(EntityTrack, Entity)
            .outerjoin(Entity, Entity.id == EntityTrack.entity_id)
            .where(EntityTrack.video_id == video_id)
            .order_by(EntityTrack.frame_ms.asc())
        )
        if start_ms is not None:
            stmt = stmt.where(EntityTrack.frame_ms >= start_ms)
        if end_ms is not None:
            stmt = stmt.where(EntityTrack.frame_ms < end_ms)
        if named_only:
            stmt = stmt.where(Entity.is_named.is_(True))
        if entity_name:
            stmt = stmt.where(Entity.name.ilike(f"%{entity_name}%"))

        rows = (await session.execute(stmt.limit(5000))).all()
        boxes = [
            {
                "frame_ms": trk.frame_ms,
                **NamedEntityBox(
                    entity_id=trk.entity_id,
                    track_id=trk.track_id,
                    name=ent.name if ent else trk.track_id,
                    label=trk.label,
                    box=NormBox(x1=trk.x1, y1=trk.y1, x2=trk.x2, y2=trk.y2),
                    confidence=trk.confidence,
                    color=ent.color if ent else "#ef4444",
                ).model_dump(mode="json"),
            }
            for trk, ent in rows
        ]
        return {"video_id": str(video_id), "count": len(boxes), "overlays": boxes}


@router.get("/videos/{video_id}/speakers")
async def get_video_speakers(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    """Return clean speaker-diarized turns & transcript segments with resolved names."""
    async with session_scope(db_factory) as session:
        turn_rows = (
            await session.execute(
                select(SpeakerTurn, Entity)
                .outerjoin(Entity, Entity.id == SpeakerTurn.entity_id)
                .where(SpeakerTurn.video_id == video_id)
                .order_by(SpeakerTurn.start_ms.asc())
            )
        ).all()

        speaker_names: dict[str, dict[str, Any]] = {}
        turns_out: list[dict[str, Any]] = []
        for turn, ent in turn_rows:
            resolved = ent.name if ent else turn.speaker_id
            color = ent.color if ent else "#3b82f6"
            speaker_names[turn.speaker_id] = {
                "speaker_id": turn.speaker_id,
                "name": resolved,
                "entity_id": str(turn.entity_id) if turn.entity_id else None,
                "color": color,
            }
            turns_out.append(
                {
                    "id": str(turn.id),
                    "speaker_id": turn.speaker_id,
                    "speaker_name": resolved,
                    "entity_id": str(turn.entity_id) if turn.entity_id else None,
                    "color": color,
                    "start_ms": turn.start_ms,
                    "end_ms": turn.end_ms,
                }
            )

        segs = (
            await session.scalars(
                select(TranscriptSegment)
                .where(TranscriptSegment.video_id == video_id)
                .order_by(TranscriptSegment.start_ms.asc())
            )
        ).all()
        transcript_out = [
            {
                "id": str(s.id),
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
                "speaker_id": s.speaker_id,
                "speaker_name": (
                    speaker_names[s.speaker_id]["name"]
                    if s.speaker_id and s.speaker_id in speaker_names
                    else s.speaker_id
                ),
                "color": (
                    speaker_names[s.speaker_id]["color"]
                    if s.speaker_id and s.speaker_id in speaker_names
                    else "#64748b"
                ),
                "language": s.language,
                "text": s.text,
            }
            for s in segs
        ]
        return {
            "video_id": str(video_id),
            "speakers": list(speaker_names.values()),
            "turns": turns_out,
            "transcript": transcript_out,
        }
