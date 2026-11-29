from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

from qdrant_client import models
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.retrieval.router import RuleRouteResult
from apps.worker.adapters.bge_m3 import BGEM3EncodedBatch, SparseVectorData
from packages.core.db.models import (
    Appearance,
    CanonicalEntity,
    EntityEventCaption,
    Event,
    OcrSpan,
    TranscriptSegment,
    Video,
)
from packages.core.db.session import session_scope
from packages.core.domain import QueryPlan
from packages.core.vector.qdrant_index import (
    DEFAULT_RESCORE_OVERSAMPLING,
    QdrantVectorIndex,
    deterministic_point_id,
)


class HybridQueryEncoder(Protocol):
    async def encode_hybrid(self, texts: Sequence[str]) -> BGEM3EncodedBatch: ...


class DenseTextQueryEncoder(Protocol):
    async def encode_text(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class ModalityCandidate:
    """Single modality/channel hit returned by parallel retrieval."""

    video_id: UUID
    library_id: UUID
    event_id: UUID | None
    start_ms: int
    end_ms: int
    modality: str
    channel: str
    score: float
    level: str = "event"
    entity_ids: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    snippet: str = ""


@dataclass(slots=True)
class CandidateFetchResult:
    """Aggregated parallel retrieval output across Qdrant and Postgres."""

    candidates: list[ModalityCandidate] = field(default_factory=list)
    anchor_candidates: list[ModalityCandidate] = field(default_factory=list)
    video_modality_flags: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    video_durations_ms: dict[UUID, int] = field(default_factory=dict)
    event_texts: dict[UUID, str] = field(default_factory=dict)
    event_keyframes: dict[UUID, list[str]] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _normalize_scores(candidates: list[ModalityCandidate]) -> list[ModalityCandidate]:
    if not candidates:
        return candidates
    max_s = max((c.score for c in candidates), default=1.0)
    if max_s <= 1.0 or max_s <= 0.0:
        return candidates
    return [
        ModalityCandidate(
            video_id=c.video_id,
            library_id=c.library_id,
            event_id=c.event_id,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            modality=c.modality,
            channel=c.channel,
            score=min(1.0, max(0.0, c.score / max_s)),
            level=c.level,
            entity_ids=c.entity_ids,
            tags=c.tags,
            snippet=c.snippet,
        )
        for c in candidates
    ]


def _build_qdrant_filter(
    library_id: UUID,
    *,
    video_id: UUID | None = None,
    level: str | None = None,
    entity_ids: Sequence[str] = (),
) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(
            key="library_id",
            match=models.MatchValue(value=str(library_id)),
        )
    ]
    if video_id is not None:
        must.append(
            models.FieldCondition(
                key="video_id",
                match=models.MatchValue(value=str(video_id)),
            )
        )
    if level:
        must.append(
            models.FieldCondition(
                key="level",
                match=models.MatchValue(value=level),
            )
        )
    if entity_ids:
        must.append(
            models.FieldCondition(
                key="entity_ids",
                match=models.MatchAny(any=list(entity_ids)),
            )
        )
    return models.Filter(must=must)


async def _query_qdrant_segments_hybrid(
    q_index: QdrantVectorIndex,
    *,
    library_id: UUID,
    video_id: UUID | None,
    plan: QueryPlan,
    bge_dense: list[float] | None,
    bge_sparse: SparseVectorData | None,
    siglip_vec: list[float] | None,
    clap_vec: list[float] | None,
    limit: int,
) -> list[ModalityCandidate]:
    if not await q_index.client.collection_exists("segments"):
        return []

    rescore_params = models.SearchParams(
        quantization=models.QuantizationSearchParams(
            rescore=True,
            oversampling=DEFAULT_RESCORE_OVERSAMPLING,
        )
    )
    q_filter = _build_qdrant_filter(
        library_id,
        video_id=video_id,
        level=plan.level if plan.level in {"event", "scene", "chapter"} else None,
    )

    prefetches: list[models.Prefetch] = []
    if bge_dense:
        prefetches.append(
            models.Prefetch(
                query=bge_dense,
                using="bge_m3",
                filter=q_filter,
                limit=limit,
                params=rescore_params,
            )
        )
    if bge_sparse and bge_sparse.indices:
        prefetches.append(
            models.Prefetch(
                query=models.SparseVector(
                    indices=bge_sparse.indices,
                    values=bge_sparse.values,
                ),
                using="bge_m3_sparse",
                filter=q_filter,
                limit=limit,
            )
        )
    if siglip_vec:
        prefetches.append(
            models.Prefetch(
                query=siglip_vec,
                using="siglip",
                filter=q_filter,
                limit=limit,
                params=rescore_params,
            )
        )
    if clap_vec:
        prefetches.append(
            models.Prefetch(
                query=clap_vec,
                using="clap",
                filter=q_filter,
                limit=limit,
                params=rescore_params,
            )
        )

    if not prefetches:
        return []

    if len(prefetches) == 1:
        resp = await q_index.client.query_points(
            collection_name="segments",
            query=prefetches[0].query,
            using=prefetches[0].using,
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
            search_params=rescore_params if prefetches[0].using != "bge_m3_sparse" else None,
        )
    else:
        resp = await q_index.client.query_points(
            collection_name="segments",
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

    inferred_mod = "vision" if (siglip_vec and not bge_dense) else "text"
    out: list[ModalityCandidate] = []
    for pt in resp.points:
        payload = dict(pt.payload or {})
        raw_vid = payload.get("video_id")
        if not raw_vid:
            continue
        out.append(
            ModalityCandidate(
                video_id=UUID(str(raw_vid)),
                library_id=UUID(str(payload.get("library_id") or library_id)),
                event_id=None,
                start_ms=int(payload.get("start_ms") or 0),
                end_ms=int(payload.get("end_ms") or 0),
                modality=inferred_mod,
                channel="qdrant_segments_hybrid",
                score=float(pt.score),
                level=str(payload.get("level") or "event"),
                entity_ids=tuple(str(x) for x in (payload.get("entity_ids") or ())),
                tags=tuple(str(x) for x in (payload.get("tags") or ())),
            )
        )
    return _normalize_scores(out)


async def _query_qdrant_entities_hybrid(
    q_index: QdrantVectorIndex,
    *,
    library_id: UUID,
    video_id: UUID | None,
    bge_dense: list[float] | None,
    bge_sparse: SparseVectorData | None,
    limit: int,
) -> list[ModalityCandidate]:
    if not bge_dense or not await q_index.client.collection_exists("entities_events"):
        return []

    rescore_params = models.SearchParams(
        quantization=models.QuantizationSearchParams(
            rescore=True,
            oversampling=DEFAULT_RESCORE_OVERSAMPLING,
        )
    )
    q_filter = _build_qdrant_filter(library_id, video_id=video_id)
    prefetches: list[models.Prefetch] = [
        models.Prefetch(
            query=bge_dense,
            using="bge_m3",
            filter=q_filter,
            limit=limit,
            params=rescore_params,
        )
    ]
    if bge_sparse and bge_sparse.indices:
        prefetches.append(
            models.Prefetch(
                query=models.SparseVector(
                    indices=bge_sparse.indices,
                    values=bge_sparse.values,
                ),
                using="bge_m3_sparse",
                filter=q_filter,
                limit=limit,
            )
        )

    if len(prefetches) == 1:
        resp = await q_index.client.query_points(
            collection_name="entities_events",
            query=bge_dense,
            using="bge_m3",
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
            search_params=rescore_params,
        )
    else:
        resp = await q_index.client.query_points(
            collection_name="entities_events",
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

    out: list[ModalityCandidate] = []
    for pt in resp.points:
        payload = dict(pt.payload or {})
        raw_vid = payload.get("video_id")
        if not raw_vid:
            continue
        out.append(
            ModalityCandidate(
                video_id=UUID(str(raw_vid)),
                library_id=UUID(str(payload.get("library_id") or library_id)),
                event_id=None,
                start_ms=int(payload.get("start_ms") or 0),
                end_ms=int(payload.get("end_ms") or 0),
                modality="entity",
                channel="qdrant_entities_events",
                score=float(pt.score),
                level=str(payload.get("level") or "entity_event"),
                entity_ids=tuple(str(x) for x in (payload.get("entity_ids") or ())),
                tags=tuple(str(x) for x in (payload.get("tags") or ())),
            )
        )
    return _normalize_scores(out)


async def _query_pg_transcript_fts(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    library_id: UUID,
    video_id: UUID | None,
    query_text: str,
    limit: int,
) -> list[ModalityCandidate]:
    q = query_text.strip()
    if not q:
        return []
    async with session_scope(session_factory) as session:
        ts_query = func.plainto_tsquery("simple", q)
        rank_expr = func.ts_rank_cd(TranscriptSegment.text_tsv, ts_query)
        stmt = (
            select(
                TranscriptSegment.video_id,
                func.lower(TranscriptSegment.span).label("start_ms"),
                func.upper(TranscriptSegment.span).label("end_ms"),
                TranscriptSegment.text,
                rank_expr.label("rank"),
            )
            .join(Video, Video.id == TranscriptSegment.video_id)
            .where(
                Video.library_id == library_id,
                TranscriptSegment.text_tsv.op("@@")(ts_query),
            )
            .order_by(rank_expr.desc())
            .limit(limit)
        )
        if video_id is not None:
            stmt = stmt.where(TranscriptSegment.video_id == video_id)
        rows = list((await session.execute(stmt)).mappings().all())

    out = [
        ModalityCandidate(
            video_id=r["video_id"],
            library_id=library_id,
            event_id=None,
            start_ms=int(r["start_ms"] or 0),
            end_ms=int(r["end_ms"] or 0),
            modality="speech",
            channel="pg_transcript_fts",
            score=float(r["rank"] or 0.5),
            level="speech",
            snippet=str(r["text"]),
        )
        for r in rows
    ]
    return _normalize_scores(out)


async def _query_pg_events_trigram(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    library_id: UUID,
    video_id: UUID | None,
    query_text: str,
    limit: int,
) -> tuple[list[ModalityCandidate], dict[UUID, str], dict[UUID, list[str]]]:
    q = query_text.strip()
    if not q:
        return [], {}, {}
    async with session_scope(session_factory) as session:
        sim_expr = func.similarity(Event.combined_text, q)
        stmt = (
            select(
                Event.id,
                Event.video_id,
                func.lower(Event.span).label("start_ms"),
                func.upper(Event.span).label("end_ms"),
                Event.combined_text,
                Event.keyframe_keys,
                sim_expr.label("sim"),
            )
            .join(Video, Video.id == Event.video_id)
            .where(
                Video.library_id == library_id,
                Event.is_idle.is_(False),
                or_(Event.combined_text.bool_op("%")(q), Event.combined_text.ilike(f"%{q}%")),
            )
            .order_by(sim_expr.desc())
            .limit(limit)
        )
        if video_id is not None:
            stmt = stmt.where(Event.video_id == video_id)
        rows = list((await session.execute(stmt)).mappings().all())

    out: list[ModalityCandidate] = []
    ev_texts: dict[UUID, str] = {}
    ev_kfs: dict[UUID, list[str]] = {}
    for r in rows:
        eid = r["id"]
        txt = str(r["combined_text"] or "")
        ev_texts[eid] = txt
        ev_kfs[eid] = list(r["keyframe_keys"] or [])
        out.append(
            ModalityCandidate(
                video_id=r["video_id"],
                library_id=library_id,
                event_id=eid,
                start_ms=int(r["start_ms"] or 0),
                end_ms=int(r["end_ms"] or 0),
                modality="text",
                channel="pg_events_trgm",
                score=max(0.1, float(r["sim"] or 0.1)),
                level="event",
                snippet=txt[:240],
            )
        )
    return _normalize_scores(out), ev_texts, ev_kfs


async def _query_pg_ocr_trigram(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    library_id: UUID,
    video_id: UUID | None,
    query_text: str,
    limit: int,
) -> list[ModalityCandidate]:
    q = query_text.strip()
    if not q:
        return []
    async with session_scope(session_factory) as session:
        sim_expr = func.similarity(OcrSpan.text, q)
        stmt = (
            select(
                OcrSpan.video_id,
                func.lower(OcrSpan.span).label("start_ms"),
                func.upper(OcrSpan.span).label("end_ms"),
                OcrSpan.text,
                sim_expr.label("sim"),
            )
            .join(Video, Video.id == OcrSpan.video_id)
            .where(
                Video.library_id == library_id,
                or_(OcrSpan.text.bool_op("%")(q), OcrSpan.text.ilike(f"%{q}%")),
            )
            .order_by(sim_expr.desc())
            .limit(limit)
        )
        if video_id is not None:
            stmt = stmt.where(OcrSpan.video_id == video_id)
        rows = list((await session.execute(stmt)).mappings().all())

    out = [
        ModalityCandidate(
            video_id=r["video_id"],
            library_id=library_id,
            event_id=None,
            start_ms=int(r["start_ms"] or 0),
            end_ms=int(r["end_ms"] or 0),
            modality="ocr",
            channel="pg_ocr_trgm",
            score=max(0.1, float(r["sim"] or 0.1)),
            level="ocr",
            snippet=str(r["text"]),
        )
        for r in rows
    ]
    return _normalize_scores(out)


async def _query_pg_entities_and_gist(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    library_id: UUID,
    video_id: UUID | None,
    entity_ids: Sequence[UUID],
    entity_names: Sequence[str],
    anchor_text: str,
    limit: int,
) -> tuple[list[ModalityCandidate], list[ModalityCandidate]]:
    ent_hits: list[ModalityCandidate] = []
    anchor_hits: list[ModalityCandidate] = []

    if not entity_ids and not entity_names and not anchor_text.strip():
        return ent_hits, anchor_hits

    async with session_scope(session_factory) as session:
        resolved_ids = list(entity_ids)
        if not resolved_ids and entity_names:
            name_conds = [CanonicalEntity.name.ilike(f"%{n}%") for n in entity_names[:5]]
            ent_stmt = select(CanonicalEntity.entity_id).where(
                CanonicalEntity.library_id == library_id,
            )
            if len(name_conds) == 1:
                ent_stmt = ent_stmt.where(name_conds[0])
            else:
                ent_stmt = ent_stmt.where(or_(*name_conds))
            resolved_ids = list((await session.scalars(ent_stmt)).all())

        if resolved_ids:
            app_stmt = (
                select(
                    Appearance.video_id,
                    Appearance.event_id,
                    Appearance.entity_id,
                    func.lower(Appearance.span).label("start_ms"),
                    func.upper(Appearance.span).label("end_ms"),
                    Appearance.confidence,
                )
                .join(Video, Video.id == Appearance.video_id)
                .where(
                    Video.library_id == library_id,
                    Appearance.entity_id.in_(resolved_ids),
                )
                .order_by(func.lower(Appearance.span).asc())
                .limit(limit)
            )
            if video_id is not None:
                app_stmt = app_stmt.where(Appearance.video_id == video_id)
            for r in (await session.execute(app_stmt)).mappings().all():
                ent_hits.append(
                    ModalityCandidate(
                        video_id=r["video_id"],
                        library_id=library_id,
                        event_id=r["event_id"],
                        start_ms=int(r["start_ms"] or 0),
                        end_ms=int(r["end_ms"] or 0),
                        modality="entity",
                        channel="pg_appearances_gist",
                        score=float(r["confidence"] or 0.9),
                        level="event",
                        entity_ids=(str(r["entity_id"]),),
                    )
                )

            eec_stmt = (
                select(
                    EntityEventCaption.event_id,
                    EntityEventCaption.entity_id,
                    EntityEventCaption.focused_caption,
                    Event.video_id,
                    func.lower(Event.span).label("start_ms"),
                    func.upper(Event.span).label("end_ms"),
                )
                .join(Event, Event.id == EntityEventCaption.event_id)
                .join(Video, Video.id == Event.video_id)
                .where(
                    Video.library_id == library_id,
                    EntityEventCaption.entity_id.in_(resolved_ids),
                )
                .limit(limit)
            )
            if video_id is not None:
                eec_stmt = eec_stmt.where(Event.video_id == video_id)
            for r in (await session.execute(eec_stmt)).mappings().all():
                ent_hits.append(
                    ModalityCandidate(
                        video_id=r["video_id"],
                        library_id=library_id,
                        event_id=r["event_id"],
                        start_ms=int(r["start_ms"] or 0),
                        end_ms=int(r["end_ms"] or 0),
                        modality="entity",
                        channel="pg_entity_event_captions",
                        score=0.95,
                        level="event",
                        entity_ids=(str(r["entity_id"]),),
                        snippet=str(r["focused_caption"] or ""),
                    )
                )

        if anchor_text.strip():
            anc = anchor_text.strip()
            anc_stmt = (
                select(
                    Event.id,
                    Event.video_id,
                    func.lower(Event.span).label("start_ms"),
                    func.upper(Event.span).label("end_ms"),
                    Event.combined_text,
                )
                .join(Video, Video.id == Event.video_id)
                .where(
                    Video.library_id == library_id,
                    Event.is_idle.is_(False),
                    Event.combined_text.ilike(f"%{anc}%"),
                )
                .limit(20)
            )
            if video_id is not None:
                anc_stmt = anc_stmt.where(Event.video_id == video_id)
            for r in (await session.execute(anc_stmt)).mappings().all():
                anchor_hits.append(
                    ModalityCandidate(
                        video_id=r["video_id"],
                        library_id=library_id,
                        event_id=r["id"],
                        start_ms=int(r["start_ms"] or 0),
                        end_ms=int(r["end_ms"] or 0),
                        modality="anchor",
                        channel="pg_anchor_events",
                        score=0.9,
                        level="event",
                        snippet=str(r["combined_text"] or "")[:200],
                    )
                )

    return _normalize_scores(ent_hits), anchor_hits


async def _hydrate_video_and_event_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    candidates: Sequence[ModalityCandidate],
    ev_texts: dict[UUID, str],
    ev_kfs: dict[UUID, list[str]],
) -> tuple[dict[UUID, dict[str, Any]], dict[UUID, int], dict[str, UUID]]:
    video_ids = sorted({c.video_id for c in candidates})
    if not video_ids:
        return {}, {}, {}

    flags_map: dict[UUID, dict[str, Any]] = {}
    dur_map: dict[UUID, int] = {}
    point_to_event: dict[str, UUID] = {}

    async with session_scope(session_factory) as session:
        v_rows = list(
            (await session.scalars(select(Video).where(Video.id.in_(video_ids)))).all()
        )
        for v in v_rows:
            flags_map[v.id] = dict(v.modality_flags or {})
            dur_map[v.id] = int(v.duration_ms)

        ev_rows = list(
            (
                await session.scalars(
                    select(Event).where(
                        Event.video_id.in_(video_ids),
                        Event.is_idle.is_(False),
                    )
                )
            ).all()
        )
        for ev in ev_rows:
            ev_texts.setdefault(ev.id, ev.combined_text or "")
            ev_kfs.setdefault(ev.id, list(ev.keyframe_keys or []))
            point_to_event[deterministic_point_id("event", ev.id)] = ev.id

    return flags_map, dur_map, point_to_event


async def fetch_candidates(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    qdrant_index: QdrantVectorIndex | None,
    library_id: UUID,
    plan: QueryPlan,
    route_result: RuleRouteResult | None = None,
    video_id: UUID | None = None,
    bge_encoder: HybridQueryEncoder | None = None,
    siglip_text_encoder: DenseTextQueryEncoder | None = None,
    clap_text_encoder: DenseTextQueryEncoder | None = None,
    per_channel_limit: int = 50,
) -> CandidateFetchResult:
    """Concurrently query Qdrant Hybrid Search and Postgres FTS/trigram/GiST indexes."""
    t_start = time.perf_counter()

    # 1) Encode query vectors concurrently
    bge_text = plan.raw_query.strip()
    siglip_text = (plan.visual_en or "").strip()
    clap_text = (plan.audio or "").strip()

    async def _encode_bge() -> tuple[list[float] | None, SparseVectorData | None]:
        if bge_encoder is None or not bge_text:
            return None, None
        res = await bge_encoder.encode_hybrid([bge_text])
        if res.dense.shape[0] == 0:
            return None, None
        return [float(x) for x in res.dense[0].tolist()], res.sparse[0]

    async def _encode_siglip() -> list[float] | None:
        if siglip_text_encoder is None or not siglip_text:
            return None
        vecs = await siglip_text_encoder.encode_text([siglip_text])
        return vecs[0] if vecs else None

    async def _encode_clap() -> list[float] | None:
        if clap_text_encoder is None or not clap_text:
            return None
        vecs = await clap_text_encoder.encode_text([clap_text])
        return vecs[0] if vecs else None

    (bge_dense, bge_sparse), siglip_vec, clap_vec = await asyncio.gather(
        _encode_bge(), _encode_siglip(), _encode_clap()
    )

    # 2) Run Qdrant hybrid queries + Postgres FTS/trigram/GiST queries in parallel
    speech_q = (plan.speech or plan.raw_query).strip()
    trgm_q = (plan.raw_query or plan.visual).strip()
    ocr_q = (plan.ocr or (route_result.quoted_phrases[0] if route_result and route_result.quoted_phrases else "")).strip()
    ent_ids = tuple(e.entity_id for e in route_result.matched_entities) if route_result else ()

    async def _qdrant_seg() -> list[ModalityCandidate]:
        if qdrant_index is None:
            return []
        return await _query_qdrant_segments_hybrid(
            qdrant_index,
            library_id=library_id,
            video_id=video_id,
            plan=plan,
            bge_dense=bge_dense,
            bge_sparse=bge_sparse,
            siglip_vec=siglip_vec,
            clap_vec=clap_vec,
            limit=per_channel_limit,
        )

    async def _qdrant_ent() -> list[ModalityCandidate]:
        if qdrant_index is None or not (plan.entities or ent_ids):
            return []
        return await _query_qdrant_entities_hybrid(
            qdrant_index,
            library_id=library_id,
            video_id=video_id,
            bge_dense=bge_dense,
            bge_sparse=bge_sparse,
            limit=per_channel_limit,
        )

    (
        q_seg_hits,
        q_ent_hits,
        pg_fts_hits,
        (pg_trgm_hits, ev_texts, ev_kfs),
        pg_ocr_hits,
        (pg_ent_hits, anchor_hits),
    ) = await asyncio.gather(
        _qdrant_seg(),
        _qdrant_ent(),
        _query_pg_transcript_fts(
            session_factory,
            library_id=library_id,
            video_id=video_id,
            query_text=speech_q,
            limit=per_channel_limit,
        ),
        _query_pg_events_trigram(
            session_factory,
            library_id=library_id,
            video_id=video_id,
            query_text=trgm_q,
            limit=per_channel_limit,
        ),
        _query_pg_ocr_trigram(
            session_factory,
            library_id=library_id,
            video_id=video_id,
            query_text=ocr_q,
            limit=per_channel_limit,
        ),
        _query_pg_entities_and_gist(
            session_factory,
            library_id=library_id,
            video_id=video_id,
            entity_ids=ent_ids,
            entity_names=plan.entities,
            anchor_text=plan.anchor,
            limit=per_channel_limit,
        ),
    )

    all_candidates = [
        *q_seg_hits,
        *q_ent_hits,
        *pg_fts_hits,
        *pg_trgm_hits,
        *pg_ocr_hits,
        *pg_ent_hits,
    ]

    flags_map, dur_map, _ = await _hydrate_video_and_event_metadata(
        session_factory,
        candidates=all_candidates,
        ev_texts=ev_texts,
        ev_kfs=ev_kfs,
    )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000, 3)
    return CandidateFetchResult(
        candidates=all_candidates,
        anchor_candidates=anchor_hits,
        video_modality_flags=flags_map,
        video_durations_ms=dur_map,
        event_texts=ev_texts,
        event_keyframes=ev_kfs,
        timings_ms={"total_fetch_ms": elapsed_ms},
    )


__all__ = [
    "CandidateFetchResult",
    "DenseTextQueryEncoder",
    "HybridQueryEncoder",
    "ModalityCandidate",
    "fetch_candidates",
]
