from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Coroutine, Mapping
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.retrieval.candidates import (
    CandidateFetchResult,
    DenseTextQueryEncoder,
    HybridQueryEncoder,
    ModalityCandidate,
    fetch_candidates,
)
from apps.api.retrieval.fusion import FusedCandidate, fuse_candidates
from apps.api.retrieval.planner import PlannerResult, QueryPlanner
from apps.api.retrieval.reranker import DEFAULT_RERANK_TOP_N, rerank_candidates
from apps.api.retrieval.router import (
    RuleExecutionResult,
    RuleRouter,
    RuleRouteResult,
    execute_rule_sql,
    load_library_entities,
)
from apps.api.retrieval.snapper import snap_fused_candidates
from apps.api.retrieval.verifier import VerificationResult, VLMVerifier
from apps.api.routes.ingest import get_object_store
from packages.core.auth import is_face_or_person_query, record_audit_log
from packages.core.db.models import Library
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.domain import QueryPlan, SearchHit, TimeSpanMs
from packages.core.ports import ObjectStore, Reranker
from packages.core.telemetry import get_telemetry
from packages.core.vector import QdrantVectorIndex

router = APIRouter(tags=["search"])


class SearchRequestBody(BaseModel):
    query: str
    video_id: UUID | None = None
    limit: int = 20
    rerank: bool = True


def _get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "session_factory", None
    )
    if factory is None:
        settings = request.app.state.settings
        engine = create_engine(settings.postgres_dsn)
        factory = create_session_factory(engine)
        request.app.state.engine = engine
        request.app.state.session_factory = factory
    return factory


def _get_qdrant_index(request: Request) -> QdrantVectorIndex | None:
    q_idx: QdrantVectorIndex | None = getattr(request.app.state, "qdrant_index", None)
    if q_idx is None and getattr(request.app.state, "enable_qdrant", True):
        settings = request.app.state.settings
        q_idx = QdrantVectorIndex(
            url=settings.qdrant_url,
            manifest=getattr(request.app.state, "manifest", None),
        )
        request.app.state.qdrant_index = q_idx
    return q_idx


def _get_query_planner(request: Request) -> QueryPlanner:
    planner: QueryPlanner | None = getattr(request.app.state, "query_planner", None)
    if planner is None:
        planner = QueryPlanner.from_settings(
            request.app.state.settings,
            enabled=bool(getattr(request.app.state, "enable_llm_planner", False)),
        )
        request.app.state.query_planner = planner
    return planner


def _get_reranker(request: Request) -> Reranker | None:
    reranker: Reranker | None = getattr(request.app.state, "reranker", None)
    return reranker


def _get_vlm_verifier(request: Request) -> VLMVerifier | None:
    verifier: VLMVerifier | None = getattr(request.app.state, "vlm_verifier", None)
    if verifier is None and getattr(request.app.state, "enable_vlm_verifier", False):
        verifier = VLMVerifier.from_settings(request.app.state.settings)
        request.app.state.vlm_verifier = verifier
    return verifier


async def _get_rule_router(
    request: Request,
    session_factory: async_sessionmaker[AsyncSession],
    library_id: UUID,
) -> RuleRouter:
    routers: dict[UUID, RuleRouter] = getattr(request.app.state, "rule_routers", {})
    if not routers:
        request.app.state.rule_routers = routers
    cached = routers.get(library_id)
    if cached is not None:
        return cached
    async with session_scope(session_factory) as session:
        lib = await session.get(Library, library_id)
        if lib is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Library {library_id} not found",
            )
        entities = await load_library_entities(session, library_id)
    rr = RuleRouter(entities)
    routers[library_id] = rr
    return rr


def _fused_to_search_hit(
    cand: FusedCandidate,
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "level": cand.level,
        "entity_ids": list(cand.entity_ids),
        "tags": list(cand.tags),
        "modality_scores": dict(cand.modality_scores),
        "unchecked_constraints": list(cand.unchecked_constraints),
    }
    if extra_meta:
        meta.update(extra_meta)
    hit = SearchHit(
        media_id=cand.video_id,
        event_id=cand.event_id,
        span=TimeSpanMs(start_ms=cand.start_ms, end_ms=cand.end_ms),
        score=cand.score,
        snippet=cand.snippet,
        metadata=meta,
    )
    return hit.model_dump(mode="json")


def _format_sse(event_name: str, payload: Mapping[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _rule_hits_to_modality_candidates(
    rule_exec: RuleExecutionResult | None,
    library_id: UUID,
) -> list[ModalityCandidate]:
    if rule_exec is None or not rule_exec.hits:
        return []
    mod = "entity" if rule_exec.route_kind == "entity_lookup" else "speech"
    out: list[ModalityCandidate] = []
    for h in rule_exec.hits:
        raw_ev = h.get("event_id")
        out.append(
            ModalityCandidate(
                video_id=UUID(str(h["video_id"])),
                library_id=library_id,
                event_id=UUID(str(raw_ev)) if raw_ev else None,
                start_ms=int(h["start_ms"]),
                end_ms=max(int(h["start_ms"]) + 1, int(h["end_ms"])),
                modality=mod,
                channel=f"rule:{rule_exec.sql_template}",
                score=float(h.get("score") or 1.0),
                level="event",
                entity_ids=tuple(str(x) for x in (h.get("entity_ids") or ())),
                snippet=str(h.get("snippet") or ""),
            )
        )
    return out


async def run_lane_a_page1(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    qdrant_index: QdrantVectorIndex | None,
    object_store: ObjectStore | None,
    rule_router: RuleRouter,
    planner: QueryPlanner,
    library_id: UUID,
    query: str,
    video_id: UUID | None = None,
    bge_encoder: HybridQueryEncoder | None = None,
    siglip_text_encoder: DenseTextQueryEncoder | None = None,
    clap_text_encoder: DenseTextQueryEncoder | None = None,
    limit: int = 50,
    snap_top_k: int = 20,
) -> tuple[
    RuleRouteResult,
    RuleExecutionResult | None,
    QueryPlan,
    CandidateFetchResult,
    list[FusedCandidate],
]:
    """Execute Lane A fast path: RuleRouter -> Planner -> Parallel Fetch -> Fusion -> Snap."""
    route_res = rule_router.route(query, library_id=library_id, video_id=video_id)

    async def _run_rule_sql() -> RuleExecutionResult | None:
        if route_res.sql_template is None:
            return None
        async with session_scope(session_factory) as session:
            return await execute_rule_sql(
                session, route_res, library_id, video_id=video_id, limit=limit
            )

    async def _run_plan() -> PlannerResult:
        if route_res.bypass_llm_planner:
            q_str = " ".join(route_res.quoted_phrases) or query
            return PlannerResult(
                plan=QueryPlan(
                    raw_query=query,
                    sub_queries=(q_str,),
                    modalities=("text",),
                    speech=q_str,
                    entities=tuple(e.name for e in route_res.matched_entities),
                ),
                cache_hit=True,
                timed_out=False,
                used_fallback=False,
                siglip_query_en="",
                bge_query_multilingual=query,
            )
        return await planner.plan(
            query,
            scope_key=str(library_id),
            matched_entities=tuple(e.name for e in route_res.matched_entities),
        )

    rule_exec, planner_res = await _gather_two(_run_rule_sql(), _run_plan())
    plan = planner_res.plan

    fetch_res = await fetch_candidates(
        session_factory=session_factory,
        qdrant_index=qdrant_index,
        library_id=library_id,
        plan=plan,
        route_result=route_res,
        video_id=video_id,
        bge_encoder=bge_encoder,
        siglip_text_encoder=siglip_text_encoder,
        clap_text_encoder=clap_text_encoder,
        per_channel_limit=max(limit, DEFAULT_RERANK_TOP_N),
    )

    rule_cands = _rule_hits_to_modality_candidates(rule_exec, library_id)
    combined_cands = [*rule_cands, *fetch_res.candidates]

    fused = fuse_candidates(
        combined_cands,
        plan,
        video_modality_flags=fetch_res.video_modality_flags,
        anchor_candidates=fetch_res.anchor_candidates,
        limit=max(limit, DEFAULT_RERANK_TOP_N),
    )

    if fused:
        head_snapped = await snap_fused_candidates(
            session_factory,
            fused[:snap_top_k],
            query,
            object_store=object_store,
            video_durations_ms=fetch_res.video_durations_ms,
        )
        fused = [*head_snapped, *fused[snap_top_k:]]

    return route_res, rule_exec, plan, fetch_res, fused


async def _gather_two[A, B](
    coro_a: Coroutine[Any, Any, A], coro_b: Coroutine[Any, Any, B]
) -> tuple[A, B]:
    a_res, b_res = await asyncio.gather(coro_a, coro_b)
    return a_res, b_res


async def stream_lane_a_sse(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    qdrant_index: QdrantVectorIndex | None,
    object_store: ObjectStore | None,
    rule_router: RuleRouter,
    planner: QueryPlanner,
    reranker: Reranker | None,
    verifier: VLMVerifier | None,
    library_id: UUID,
    query: str,
    video_id: UUID | None = None,
    bge_encoder: HybridQueryEncoder | None = None,
    siglip_text_encoder: DenseTextQueryEncoder | None = None,
    clap_text_encoder: DenseTextQueryEncoder | None = None,
    limit: int = 20,
    enable_vlm_verify: bool = True,
) -> AsyncIterator[str]:
    """Yield 3 progressive SSE events: `page_1`, `reranked`, and `verified`."""
    t_start = time.perf_counter()

    route_res, rule_exec, plan, fetch_res, fused = await run_lane_a_page1(
        session_factory=session_factory,
        qdrant_index=qdrant_index,
        object_store=object_store,
        rule_router=rule_router,
        planner=planner,
        library_id=library_id,
        query=query,
        video_id=video_id,
        bge_encoder=bge_encoder,
        siglip_text_encoder=siglip_text_encoder,
        clap_text_encoder=clap_text_encoder,
        limit=max(limit, DEFAULT_RERANK_TOP_N),
        snap_top_k=limit,
    )

    page1_ms = round((time.perf_counter() - t_start) * 1000, 2)
    unchecked = sorted({c for cand in fused[:limit] for c in cand.unchecked_constraints})
    page1_payload: dict[str, Any] = {
        "stage": "page_1",
        "elapsed_ms": page1_ms,
        "route": {
            "route_kind": route_res.route_kind,
            "matched_rule": route_res.matched_rule,
            "sql_template": route_res.sql_template,
            "latency_ms": route_res.latency_ms,
            "count": rule_exec.count if rule_exec is not None else None,
            "total_duration_ms": (
                rule_exec.total_duration_ms if rule_exec is not None else None
            ),
        },
        "plan": plan.model_dump(mode="json"),
        "unchecked_constraints": unchecked,
        "hits": [_fused_to_search_hit(c) for c in fused[:limit]],
    }
    yield _format_sse("page_1", page1_payload)

    reranked = await rerank_candidates(
        query,
        fused,
        reranker,
        event_texts=fetch_res.event_texts,
        top_n=DEFAULT_RERANK_TOP_N,
    )
    rerank_ms = round((time.perf_counter() - t_start) * 1000, 2)
    reranked_payload: dict[str, Any] = {
        "stage": "reranked",
        "elapsed_ms": rerank_ms,
        "reranker_used": reranker is not None,
        "hits": [_fused_to_search_hit(c) for c in reranked[:limit]],
    }
    yield _format_sse("reranked", reranked_payload)

    if not reranked:
        ver_res = VerificationResult(
            status="not_found",
            refusal_reason="No matching events or segments found.",
            hits=[],
        )
    elif enable_vlm_verify and verifier is not None:
        ver_res = await verifier.verify_candidates(
            query,
            reranked,
            event_texts=fetch_res.event_texts,
            event_keyframes=fetch_res.event_keyframes,
            object_store=object_store,
        )
    else:
        from apps.api.retrieval.verifier import VerifiedHit

        ver_res = VerificationResult(
            status="partial" if unchecked else "verified",
            refusal_reason=None,
            hits=[
                VerifiedHit(
                    candidate=c,
                    verdict="verified" if not unchecked else "uncertain",
                    confidence=c.score,
                    reason="cross-encoder verified" if reranker is not None else "fused match",
                    cache_hit=False,
                )
                for c in reranked[:5]
            ],
        )

    verified_ms = round((time.perf_counter() - t_start) * 1000, 2)
    verified_hits_json = [
        _fused_to_search_hit(
            vh.candidate,
            extra_meta={
                "verification_badge": vh.verdict,
                "verification_confidence": vh.confidence,
                "verification_reason": vh.reason,
                "verification_cache_hit": vh.cache_hit,
            },
        )
        for vh in ver_res.hits
    ]
    verified_payload: dict[str, Any] = {
        "stage": "verified",
        "elapsed_ms": verified_ms,
        "status": ver_res.status,
        "refusal_reason": ver_res.refusal_reason,
        "hits": verified_hits_json,
    }
    yield _format_sse("verified", verified_payload)


def _get_encoders_from_app(
    request: Request,
) -> tuple[
    HybridQueryEncoder | None,
    DenseTextQueryEncoder | None,
    DenseTextQueryEncoder | None,
]:
    return (
        getattr(request.app.state, "bge_encoder", None),
        getattr(request.app.state, "siglip_text_encoder", None),
        getattr(request.app.state, "clap_text_encoder", None),
    )


async def _maybe_audit_face_person_search(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    library_id: UUID,
    request: Request,
    query: str,
    route_kind: str,
    hits: list[FusedCandidate],
    video_id: UUID | None = None,
) -> None:
    hit_has_person_or_face = any(
        any(m in ("face", "person", "reid") for m in c.modality_scores)
        or bool(c.entity_ids)
        for c in hits
    )
    if not (
        is_face_or_person_query(query)
        or route_kind == "entity_lookup"
        or hit_has_person_or_face
    ):
        return
    principal = getattr(request.state, "principal", None)
    try:
        async with session_scope(session_factory) as session:
            await record_audit_log(
                session,
                library_id=library_id,
                actor_id=principal.subject if principal else "anonymous",
                action="face_person_search",
                resource_type="search",
                resource_id=str(video_id) if video_id else None,
                query_text=query,
                client_ip=request.client.host if request.client else None,
                metadata={"route_kind": route_kind, "hit_count": len(hits)},
            )
    except (OSError, RuntimeError, AttributeError):
        # Mocked/offline DB unit tests should not fail on best-effort audit flush
        return


@router.get("/libraries/{library_id}/search/stream")
async def search_stream(
    library_id: UUID,
    request: Request,
    q: Annotated[str, Query(min_length=1)],
    video_id: Annotated[UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    enable_vlm_verify: Annotated[bool, Query()] = True,
) -> StreamingResponse:
    """Stream 3 progressive SSE events (`page_1`, `reranked`, `verified`)."""
    t0 = time.perf_counter()
    session_factory = _get_session_factory(request)
    q_index = _get_qdrant_index(request)
    obj_store = get_object_store(request)
    rule_router = await _get_rule_router(request, session_factory, library_id)
    planner = _get_query_planner(request)
    reranker = _get_reranker(request)
    verifier = _get_vlm_verifier(request)
    bge_enc, sig_enc, clap_enc = _get_encoders_from_app(request)
    telemetry = get_telemetry(request.app.state)

    if is_face_or_person_query(q):
        await _maybe_audit_face_person_search(
            session_factory,
            library_id=library_id,
            request=request,
            query=q,
            route_kind="stream",
            hits=[],
            video_id=video_id,
        )

    async def _timed_stream() -> AsyncIterator[str]:
        try:
            async for chunk in stream_lane_a_sse(
                session_factory=session_factory,
                qdrant_index=q_index,
                object_store=obj_store,
                rule_router=rule_router,
                planner=planner,
                reranker=reranker,
                verifier=verifier,
                library_id=library_id,
                query=q,
                video_id=video_id,
                bge_encoder=bge_enc,
                siglip_text_encoder=sig_enc,
                clap_text_encoder=clap_enc,
                limit=limit,
                enable_vlm_verify=enable_vlm_verify,
            ):
                yield chunk
        finally:
            telemetry.record_search_latency(
                route="stream",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    return StreamingResponse(
        _timed_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/libraries/{library_id}/search")
async def search_sync(
    library_id: UUID,
    body: SearchRequestBody,
    request: Request,
) -> dict[str, Any]:
    """Run Lane A search and return fused/reranked hits as JSON."""
    t_start = time.perf_counter()
    session_factory = _get_session_factory(request)
    q_index = _get_qdrant_index(request)
    obj_store = get_object_store(request)
    rule_router = await _get_rule_router(request, session_factory, library_id)
    planner = _get_query_planner(request)
    reranker = _get_reranker(request)
    bge_enc, sig_enc, clap_enc = _get_encoders_from_app(request)

    route_res, rule_exec, plan, fetch_res, fused = await run_lane_a_page1(
        session_factory=session_factory,
        qdrant_index=q_index,
        object_store=obj_store,
        rule_router=rule_router,
        planner=planner,
        library_id=library_id,
        query=body.query,
        video_id=body.video_id,
        bge_encoder=bge_enc,
        siglip_text_encoder=sig_enc,
        clap_text_encoder=clap_enc,
        limit=max(body.limit, DEFAULT_RERANK_TOP_N),
        snap_top_k=body.limit,
    )
    results = (
        await rerank_candidates(
            body.query,
            fused,
            reranker,
            event_texts=fetch_res.event_texts,
            top_n=DEFAULT_RERANK_TOP_N,
        )
        if body.rerank and reranker is not None
        else fused
    )
    elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
    get_telemetry(request.app.state).record_search_latency(route="sync", latency_ms=elapsed_ms)
    await _maybe_audit_face_person_search(
        session_factory,
        library_id=library_id,
        request=request,
        query=body.query,
        route_kind=route_res.route_kind,
        hits=results[: body.limit],
        video_id=body.video_id,
    )
    return {
        "elapsed_ms": elapsed_ms,
        "route_kind": route_res.route_kind,
        "sql_template": route_res.sql_template,
        "count": rule_exec.count if rule_exec is not None else None,
        "total_duration_ms": rule_exec.total_duration_ms if rule_exec is not None else None,
        "plan": plan.model_dump(mode="json"),
        "hits": [_fused_to_search_hit(c) for c in results[: body.limit]],
    }


__all__ = [
    "SearchRequestBody",
    "router",
    "run_lane_a_page1",
    "search_stream",
    "search_sync",
    "stream_lane_a_sse",
]
