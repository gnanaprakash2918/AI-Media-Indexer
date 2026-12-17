from __future__ import annotations

import asyncio
import time
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_app_settings, get_db_factory
from apps.worker.adapters import EmbeddingGemma2Adapter, MultimodalEmbedder
from packages.core.config import Settings
from packages.core.db import Event, TranscriptSegment, session_scope
from packages.core.domain import SearchHit
from packages.core.vector import QdrantVectorIndex, VectorSearchHit

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    video_ids: list[uuid.UUID] | None = None
    domain: str | None = None
    views: list[str] = Field(default_factory=lambda: ["fused", "text", "visual", "audio"])
    limit: int = Field(default=20, ge=1, le=100)


class SearchResponse(BaseModel):
    query: str
    total: int
    latency_ms: float
    hits: list[SearchHit]


def _get_query_embedder(request: Request, settings: Settings) -> MultimodalEmbedder:
    cached = getattr(request.app.state, "query_embedder", None)
    if cached is not None:
        return cached
    embedder = EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    request.app.state.query_embedder = embedder
    return embedder


def rrf_fuse_hits(
    vector_hits: list[VectorSearchHit],
    lexical_rows: list[tuple[uuid.UUID, uuid.UUID, int, int, int | None, str]],
    *,
    limit: int,
    k: int = 60,
) -> list[SearchHit]:
    """Fuse Qdrant multi-view hits and Postgres lexical hits via Reciprocal Rank Fusion."""
    merged: dict[str, dict[str, Any]] = {}

    for rank, vh in enumerate(vector_hits, start=1):
        key = vh.event_id or vh.point_id
        entry = merged.setdefault(
            key,
            {
                "video_id": uuid.UUID(vh.video_id),
                "event_id": uuid.UUID(vh.event_id) if vh.event_id else None,
                "start_ms": vh.start_ms,
                "end_ms": vh.end_ms,
                "best_frame_ms": vh.best_frame_ms,
                "score": 0.0,
                "snippet": "",
                "modalities": set(),
            },
        )
        entry["score"] += 1.0 / (k + rank)
        entry["modalities"].update(vh.payload.get("modalities") or ["vector"])

    for rank, (ev_id, vid_id, start_ms, end_ms, best_frame_ms, snippet) in enumerate(
        lexical_rows, start=1
    ):
        key = str(ev_id)
        entry = merged.setdefault(
            key,
            {
                "video_id": vid_id,
                "event_id": ev_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "best_frame_ms": best_frame_ms,
                "score": 0.0,
                "snippet": snippet,
                "modalities": set(),
            },
        )
        entry["score"] += 1.2 / (k + rank)
        if snippet and not entry["snippet"]:
            entry["snippet"] = snippet
        entry["modalities"].add("lexical")

    ordered = sorted(merged.values(), key=lambda x: x["score"], reverse=True)[:limit]
    return [
        SearchHit(
            video_id=item["video_id"],
            event_id=item["event_id"],
            start_ms=item["start_ms"],
            end_ms=item["end_ms"],
            best_frame_ms=item["best_frame_ms"],
            score=round(float(item["score"]), 6),
            snippet=item["snippet"],
            matched_modalities=sorted(item["modalities"]),
        )
        for item in ordered
    ]


@router.post("/search", response_model=SearchResponse)
async def hybrid_search(
    body: SearchRequest,
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> SearchResponse:
    t0 = time.perf_counter()
    embedder = _get_query_embedder(request, settings)
    q_vec = (await embedder.embed_texts([body.query]))[0].tolist()
    query_vectors = {view: q_vec for view in body.views}

    qdrant: QdrantVectorIndex = getattr(request.app.state, "qdrant_index", None) or QdrantVectorIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    owns_qdrant = getattr(request.app.state, "qdrant_index", None) is None

    async def _run_qdrant() -> list[VectorSearchHit]:
        try:
            return await qdrant.query_multiview_rrf(
                query_vectors,
                limit=body.limit * 2,
                video_ids=[str(v) for v in body.video_ids] if body.video_ids else None,
                domain=body.domain,
            )
        except Exception:
            return []

    async def _run_sql() -> list[tuple[uuid.UUID, uuid.UUID, int, int, int | None, str]]:
        async with session_scope(db_factory) as session:
            tsq = func.plainto_tsquery("simple", body.query)
            like_pattern = f"%{body.query}%"
            stmt = select(
                Event.id,
                Event.video_id,
                Event.start_ms,
                Event.end_ms,
                Event.best_frame_ms,
                func.coalesce(Event.caption, Event.transcript_text, Event.ocr_text),
            ).where(
                or_(
                    Event.search_tsv.op("@@")(tsq),
                    Event.transcript_text.ilike(like_pattern),
                    Event.ocr_text.ilike(like_pattern),
                    Event.caption.ilike(like_pattern),
                )
            )
            if body.video_ids:
                stmt = stmt.where(Event.video_id.in_(body.video_ids))
            rows = (await session.execute(stmt.limit(body.limit * 2))).all()
            return [(r[0], r[1], r[2], r[3], r[4], r[5] or "") for r in rows]

    try:
        vec_hits, sql_rows = await asyncio.gather(_run_qdrant(), _run_sql())
    finally:
        if owns_qdrant:
            await qdrant.close()

    hits = rrf_fuse_hits(vec_hits, sql_rows, limit=body.limit)

    # Hydrate missing snippets from Event rows for pure vector hits
    missing_ids = [h.event_id for h in hits if h.event_id is not None and not h.snippet]
    if missing_ids:
        async with session_scope(db_factory) as session:
            rows = (
                await session.execute(
                    select(Event.id, Event.transcript_text, Event.caption, Event.ocr_text).where(
                        Event.id.in_(missing_ids)
                    )
                )
            ).all()
            snippet_map = {
                r[0]: (r[2] or r[1] or r[3] or "").strip()
                for r in rows
            }
            for h in hits:
                if h.event_id in snippet_map:
                    h.snippet = snippet_map[h.event_id]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return SearchResponse(query=body.query, total=len(hits), latency_ms=elapsed_ms, hits=hits)


@router.get("/videos/{video_id}/timeline")
async def get_video_timeline(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        events = (
            await session.scalars(
                select(Event).where(Event.video_id == video_id).order_by(Event.start_ms.asc())
            )
        ).all()
        segments = (
            await session.scalars(
                select(TranscriptSegment)
                .where(TranscriptSegment.video_id == video_id)
                .order_by(TranscriptSegment.start_ms.asc())
            )
        ).all()
        if not events and not segments:
            # Verify video exists or return empty timeline cleanly
            from packages.core.db import Video

            v = await session.scalar(select(Video).where(Video.id == video_id))
            if v is None:
                raise HTTPException(status_code=404, detail="Video not found")
        return {
            "video_id": str(video_id),
            "events": [
                {
                    "id": str(e.id),
                    "start_ms": e.start_ms,
                    "end_ms": e.end_ms,
                    "best_frame_ms": e.best_frame_ms,
                    "caption": e.caption,
                    "transcript_text": e.transcript_text,
                    "ocr_text": e.ocr_text,
                }
                for e in events
            ],
            "transcript": [
                {
                    "id": str(s.id),
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "speaker_id": s.speaker_id,
                    "language": s.language,
                    "text": s.text,
                    "words": s.words_json,
                }
                for s in segments
            ],
        }
