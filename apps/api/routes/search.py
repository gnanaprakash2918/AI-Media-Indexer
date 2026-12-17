from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_app_settings, get_db_factory, get_object_store
from apps.api.retrieval import (
    QueryPlanner,
    VLMHitVerifier,
    check_library_coverage_status,
    join_temporal_intervals,
    lookup_entity_spans,
    lookup_exact_quote_spans,
    route_query,
    snap_hit_to_words,
)
from apps.worker.adapters import EmbeddingGemma2Adapter, MultimodalEmbedder
from packages.core.config import Settings
from packages.core.db import (
    Entity,
    EntityTrack,
    Event,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    session_scope,
)
from packages.core.domain import NamedEntityBox, NormBox, SearchHit
from packages.core.storage import ObjectStore
from packages.core.vector import QdrantVectorIndex, VectorSearchHit

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    video_ids: list[uuid.UUID] | None = None
    domain: str | None = None
    views: list[str] = Field(default_factory=lambda: ["fused", "text", "visual", "audio"])
    limit: int = Field(default=20, ge=1, le=100)
    verify: bool = False
    use_planner: bool = False


class SearchResponse(BaseModel):
    query: str
    route_kind: str = "semantic"
    coverage_status: str = "complete"
    answer_status: str = "found"  # found | not_found | not_indexed_yet
    exact_count: int | None = None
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


async def _retrieve_clause(
    clause: str,
    *,
    embedder: MultimodalEmbedder,
    qdrant: QdrantVectorIndex,
    db_factory: async_sessionmaker[AsyncSession],
    views: list[str],
    video_ids: list[uuid.UUID] | None,
    domain: str | None,
    limit: int,
) -> list[SearchHit]:
    q_vec = (await embedder.embed_texts([clause]))[0].tolist()
    query_vectors = {view: q_vec for view in views}

    async def _run_qdrant() -> list[VectorSearchHit]:
        try:
            return await qdrant.query_multiview_rrf(
                query_vectors,
                limit=limit * 2,
                video_ids=[str(v) for v in video_ids] if video_ids else None,
                domain=domain,
            )
        except Exception:
            return []

    async def _run_sql() -> list[tuple[uuid.UUID, uuid.UUID, int, int, int | None, str]]:
        async with session_scope(db_factory) as session:
            tsq = func.plainto_tsquery("simple", clause)
            like_pattern = f"%{clause}%"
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
            if video_ids:
                stmt = stmt.where(Event.video_id.in_(video_ids))
            rows = (await session.execute(stmt.limit(limit * 2))).all()
            return [(r[0], r[1], r[2], r[3], r[4], r[5] or "") for r in rows]

    vec_hits, sql_rows = await asyncio.gather(_run_qdrant(), _run_sql())
    return rrf_fuse_hits(vec_hits, sql_rows, limit=limit)


async def _hydrate_hits(
    hits: list[SearchHit],
    query: str,
    db_factory: async_sessionmaker[AsyncSession],
) -> list[SearchHit]:
    """Attach missing snippets, snap bounds to words, and populate red entity boxes + speakers."""
    if not hits:
        return hits
    hydrated: list[SearchHit] = []
    async with session_scope(db_factory) as session:
        event_ids = [h.event_id for h in hits if h.event_id is not None]
        ev_map: dict[uuid.UUID, str] = {}
        if event_ids:
            rows = (
                await session.execute(
                    select(Event.id, Event.caption, Event.transcript_text, Event.ocr_text).where(
                        Event.id.in_(event_ids)
                    )
                )
            ).all()
            ev_map = {r[0]: (r[1] or r[2] or r[3] or "").strip() for r in rows}

        for h in hits:
            snippet = h.snippet or (ev_map.get(h.event_id, "") if h.event_id else "")
            updated = h.model_copy(update={"snippet": snippet})

            # Word snapping + speaker lookup inside hit interval
            tr_rows = (
                await session.scalars(
                    select(TranscriptSegment).where(
                        TranscriptSegment.video_id == h.video_id,
                        TranscriptSegment.end_ms > h.start_ms,
                        TranscriptSegment.start_ms < h.end_ms,
                    )
                )
            ).all()
            all_words = [w for tr in tr_rows for w in (tr.words_json or [])]
            if all_words:
                updated = snap_hit_to_words(updated, all_words, query)

            spk_rows = (
                await session.execute(
                    select(SpeakerTurn.speaker_id, Entity.name)
                    .outerjoin(Entity, Entity.id == SpeakerTurn.entity_id)
                    .where(
                        SpeakerTurn.video_id == h.video_id,
                        SpeakerTurn.end_ms > updated.start_ms,
                        SpeakerTurn.start_ms < updated.end_ms,
                    )
                )
            ).all()
            speakers = sorted({name or spk for spk, name in spk_rows if (name or spk)})

            trk_rows = (
                await session.execute(
                    select(EntityTrack, Entity)
                    .outerjoin(Entity, Entity.id == EntityTrack.entity_id)
                    .where(
                        EntityTrack.video_id == h.video_id,
                        EntityTrack.frame_ms >= updated.start_ms,
                        EntityTrack.frame_ms <= updated.end_ms,
                    )
                    .limit(12)
                )
            ).all()
            seen_tracks: set[str] = set()
            boxes: list[NamedEntityBox] = []
            for trk, ent in trk_rows:
                if trk.track_id in seen_tracks:
                    continue
                seen_tracks.add(trk.track_id)
                boxes.append(
                    NamedEntityBox(
                        entity_id=trk.entity_id,
                        track_id=trk.track_id,
                        name=ent.name if ent else trk.track_id,
                        label=trk.label,
                        box=NormBox(x1=trk.x1, y1=trk.y1, x2=trk.x2, y2=trk.y2),
                        confidence=trk.confidence,
                        color=ent.color if ent else "#ef4444",
                    )
                )

            hydrated.append(
                updated.model_copy(update={"entity_boxes": boxes, "speakers": speakers})
            )
    return hydrated


async def execute_hybrid_search(
    body: SearchRequest,
    *,
    embedder: MultimodalEmbedder,
    qdrant: QdrantVectorIndex,
    db_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    settings: Settings,
) -> SearchResponse:
    t0 = time.perf_counter()
    async with session_scope(db_factory) as session:
        coverage = await check_library_coverage_status(session, video_ids=body.video_ids)
        route = await route_query(body.query, session, video_ids=body.video_ids)
        quote_spans = (
            await lookup_exact_quote_spans(session, route.quoted_phrases, video_ids=body.video_ids)
            if route.quoted_phrases
            else []
        )
        entity_spans = (
            await lookup_entity_spans(
                session,
                [eid for eid, _ in route.matched_entities],
                video_ids=body.video_ids,
            )
            if route.matched_entities
            else []
        )

    hits: list[SearchHit] = []
    if route.route_kind == "exact_quote" and quote_spans:
        hits = [
            SearchHit(
                video_id=vid,
                event_id=ev_id,
                start_ms=s_ms,
                end_ms=e_ms,
                best_frame_ms=(s_ms + e_ms) // 2,
                score=1.0,
                snippet=txt,
                matched_modalities=["exact_quote"],
            )
            for vid, ev_id, s_ms, e_ms, txt in quote_spans[: body.limit]
        ]
    elif route.route_kind == "temporal" and route.clause_a and route.clause_b and route.temporal_op:
        hits_a, hits_b = await asyncio.gather(
            _retrieve_clause(
                route.clause_a,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                views=body.views,
                video_ids=body.video_ids,
                domain=body.domain,
                limit=body.limit,
            ),
            _retrieve_clause(
                route.clause_b,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                views=body.views,
                video_ids=body.video_ids,
                domain=body.domain,
                limit=body.limit,
            ),
        )
        hits = join_temporal_intervals(
            hits_a,
            hits_b,
            op=route.temporal_op,
            within_ms=route.within_ms or 30_000,
        )[: body.limit]
    else:
        search_text = body.query
        if body.use_planner:
            planner = QueryPlanner(
                base_url=settings.vllm_base_url,
                model=settings.vllm_model,
                api_key=settings.vllm_api_key,
            )
            plan = await planner.plan(body.query)
            search_text = " ".join(p for p in (plan.visual, plan.speech, plan.ocr, plan.audio) if p) or body.query

        hits = await _retrieve_clause(
            search_text,
            embedder=embedder,
            qdrant=qdrant,
            db_factory=db_factory,
            views=body.views,
            video_ids=body.video_ids,
            domain=body.domain,
            limit=body.limit,
        )
        if entity_spans:
            ent_hits = [
                SearchHit(
                    video_id=vid,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    best_frame_ms=(s_ms + e_ms) // 2,
                    score=0.95,
                    snippet=label,
                    matched_modalities=["entity_appearance"],
                )
                for vid, s_ms, e_ms, label in entity_spans
            ]
            hits = (ent_hits + hits)[: body.limit]

    if route.aggregate_mode == "first" and hits:
        hits = [min(hits, key=lambda h: (str(h.video_id), h.start_ms))]
    elif route.aggregate_mode == "last" and hits:
        hits = [max(hits, key=lambda h: (str(h.video_id), h.start_ms))]

    hits = await _hydrate_hits(hits, body.query, db_factory)

    if body.verify and hits:
        verifier = VLMHitVerifier(
            base_url=settings.vllm_base_url,
            model=settings.vllm_model,
            api_key=settings.vllm_api_key,
        )
        hits = await verifier.verify_hits(body.query, hits, object_store, top_k=5)

    exact_count = len(hits) if route.aggregate_mode == "count" else None
    answer_status = "found" if hits else ("not_indexed_yet" if coverage in {"not_indexed_yet", "empty"} else "not_found")
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return SearchResponse(
        query=body.query,
        route_kind=route.route_kind,
        coverage_status=coverage,
        answer_status=answer_status,
        exact_count=exact_count,
        total=len(hits),
        latency_ms=elapsed_ms,
        hits=hits,
    )


@router.post("/search", response_model=SearchResponse)
async def hybrid_search(
    body: SearchRequest,
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> SearchResponse:
    embedder = _get_query_embedder(request, settings)
    qdrant: QdrantVectorIndex = getattr(request.app.state, "qdrant_index", None) or QdrantVectorIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    owns_qdrant = getattr(request.app.state, "qdrant_index", None) is None
    try:
        return await execute_hybrid_search(
            body,
            embedder=embedder,
            qdrant=qdrant,
            db_factory=db_factory,
            object_store=object_store,
            settings=settings,
        )
    finally:
        if owns_qdrant:
            await qdrant.close()


@router.get("/search/stream")
async def stream_search(
    query: Annotated[str, Query(min_length=1)],
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    limit: Annotated[int, Query(ge=1, le=50)] = 15,
    verify: bool = False,
) -> StreamingResponse:
    """Progressive SSE search: emits fast Stage-1 hits immediately, then verified patch."""
    embedder = _get_query_embedder(request, settings)

    async def _gen() -> AsyncIterator[str]:
        qdrant: QdrantVectorIndex = getattr(request.app.state, "qdrant_index", None) or QdrantVectorIndex(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            dim=settings.embedding_dim,
        )
        owns_qdrant = getattr(request.app.state, "qdrant_index", None) is None
        try:
            fast_req = SearchRequest(query=query, limit=limit, verify=False)
            stage1 = await execute_hybrid_search(
                fast_req,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                object_store=object_store,
                settings=settings,
            )
            yield f"event: hits\ndata: {stage1.model_dump_json()}\n\n"

            if verify and stage1.hits:
                verifier = VLMHitVerifier(
                    base_url=settings.vllm_base_url,
                    model=settings.vllm_model,
                    api_key=settings.vllm_api_key,
                )
                verified = await verifier.verify_hits(query, stage1.hits, object_store, top_k=5)
                patched = stage1.model_copy(update={"hits": verified, "total": len(verified)})
                yield f"event: patch\ndata: {patched.model_dump_json()}\n\n"

            yield f"event: done\ndata: {json.dumps({'status': 'complete'})}\n\n"
        finally:
            if owns_qdrant:
                await qdrant.close()

    return StreamingResponse(_gen(), media_type="text/event-stream")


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
        turn_rows = (
            await session.execute(
                select(SpeakerTurn.speaker_id, Entity.name, Entity.color)
                .outerjoin(Entity, Entity.id == SpeakerTurn.entity_id)
                .where(SpeakerTurn.video_id == video_id)
            )
        ).all()
        speaker_meta = {
            spk: {"name": name or spk, "color": color or "#3b82f6"}
            for spk, name, color in turn_rows
        }
        if not events and not segments:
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
                    "metadata": e.metadata_json,
                }
                for e in events
            ],
            "transcript": [
                {
                    "id": str(s.id),
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "speaker_id": s.speaker_id,
                    "speaker_name": (
                        speaker_meta[s.speaker_id]["name"]
                        if s.speaker_id and s.speaker_id in speaker_meta
                        else s.speaker_id
                    ),
                    "color": (
                        speaker_meta[s.speaker_id]["color"]
                        if s.speaker_id and s.speaker_id in speaker_meta
                        else "#64748b"
                    ),
                    "language": s.language,
                    "text": s.text,
                    "words": s.words_json,
                }
                for s in segments
            ],
        }
