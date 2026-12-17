from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_app_settings, get_db_factory
from apps.worker.adapters.enrichment import enrich_entity_external
from packages.core.config import Settings
from packages.core.db import (
    Appearance,
    Chapter,
    Entity,
    EntityEdge,
    EventLink,
    Scene,
    Video,
    VideoSummary,
    session_scope,
)

router = APIRouter(tags=["graph"])


@router.get("/videos/{video_id}/hierarchy")
async def get_video_hierarchy(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        summary = await session.scalar(select(VideoSummary).where(VideoSummary.video_id == video_id))
        chapters = (
            await session.scalars(
                select(Chapter).where(Chapter.video_id == video_id).order_by(Chapter.chapter_index.asc())
            )
        ).all()
        scenes = (
            await session.scalars(
                select(Scene).where(Scene.video_id == video_id).order_by(Scene.scene_index.asc())
            )
        ).all()
        links = (
            await session.scalars(select(EventLink).where(EventLink.video_id == video_id))
        ).all()

        return {
            "video_id": str(video_id),
            "global_summary": summary.global_summary if summary else "",
            "themes": summary.themes_json if summary else [],
            "open_threads": summary.open_threads_json if summary else [],
            "chapters": [
                {
                    "id": str(c.id),
                    "chapter_index": c.chapter_index,
                    "title": c.title,
                    "summary": c.summary,
                    "start_ms": c.start_ms,
                    "end_ms": c.end_ms,
                }
                for c in chapters
            ],
            "scenes": [
                {
                    "id": str(s.id),
                    "scene_index": s.scene_index,
                    "title": s.title,
                    "summary": s.summary,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "entity_ids": s.entity_ids_json,
                }
                for s in scenes
            ],
            "links": [
                {
                    "id": str(lnk.id),
                    "source_event_id": str(lnk.source_event_id),
                    "target_event_id": str(lnk.target_event_id),
                    "link_type": lnk.link_type,
                    "evidence": lnk.evidence,
                }
                for lnk in links
            ],
        }


@router.get("/graph/social")
async def get_social_graph(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    video_id: uuid.UUID | None = None,
    entity_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    """Return PostgreSQL-backed social co-occurrence nodes and edges."""
    async with session_scope(db_factory) as session:
        stmt = select(EntityEdge)
        if video_id is not None:
            stmt = stmt.where(EntityEdge.video_id == video_id)
        if entity_id is not None:
            stmt = stmt.where(
                or_(
                    EntityEdge.source_entity_id == entity_id,
                    EntityEdge.target_entity_id == entity_id,
                )
            )
        edges = (await session.scalars(stmt.order_by(EntityEdge.co_occurrence_count.desc()))).all()
        ent_ids = {e.source_entity_id for e in edges} | {e.target_entity_id for e in edges}
        if entity_id is not None:
            ent_ids.add(entity_id)

        entities = (
            (await session.scalars(select(Entity).where(Entity.id.in_(list(ent_ids))))).all()
            if ent_ids
            else []
        )
        return {
            "nodes": [
                {
                    "id": str(ent.id),
                    "name": ent.name,
                    "entity_type": ent.entity_type,
                    "color": ent.color,
                    "is_named": ent.is_named,
                }
                for ent in entities
            ],
            "edges": [
                {
                    "id": str(e.id),
                    "video_id": str(e.video_id),
                    "source": str(e.source_entity_id),
                    "target": str(e.target_entity_id),
                    "co_occurrence_count": e.co_occurrence_count,
                    "shared_duration_ms": e.shared_duration_ms,
                    "relationship_hint": e.relationship_hint,
                }
                for e in edges
            ],
        }


@router.get("/entities/{entity_id}/appearances")
async def get_entity_appearances(
    entity_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        ent = await session.scalar(select(Entity).where(Entity.id == entity_id))
        if ent is None:
            raise HTTPException(status_code=404, detail="Entity not found")
        rows = (
            await session.execute(
                select(Appearance, Video.title)
                .join(Video, Video.id == Appearance.video_id)
                .where(Appearance.entity_id == entity_id)
                .order_by(Appearance.start_ms.asc())
            )
        ).all()
        return {
            "entity": {"id": str(ent.id), "name": ent.name, "color": ent.color},
            "appearances": [
                {
                    "id": str(app.id),
                    "video_id": str(app.video_id),
                    "video_title": title,
                    "start_ms": app.start_ms,
                    "end_ms": app.end_ms,
                    "source": app.source,
                    "confidence": app.confidence,
                }
                for app, title in rows
            ],
        }


@router.post("/entities/{entity_id}/enrich")
async def enrich_entity(
    entity_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        ent = await session.scalar(select(Entity).where(Entity.id == entity_id))
        if ent is None:
            raise HTTPException(status_code=404, detail="Entity not found")
        data = await enrich_entity_external(ent.name, settings)
        ent.metadata_json = {**ent.metadata_json, "external_enrichment": data}
        return {"entity_id": str(ent.id), "name": ent.name, "enrichment": data}
