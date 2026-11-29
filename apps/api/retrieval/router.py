from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import (
    Appearance,
    CanonicalEntity,
    Event,
    OcrSpan,
    TranscriptSegment,
    Video,
    Word,
)

RouteKind = Literal[
    "exact_quote",
    "entity_lookup",
    "aggregate_count",
    "temporal_extremum",
    "duration_query",
    "hybrid",
]

_QUOTED_RE = re.compile(r'"([^"]+)"|\'([^\']+)\'|“([^”]+)”|‘([^’]+)’')
_HOW_MANY_RE = re.compile(
    r"\b(how many|count of|number of|total times|how often)\b", re.IGNORECASE
)
_HOW_LONG_RE = re.compile(
    r"\b(how long|total duration|duration of|how much time)\b", re.IGNORECASE
)
_FIRST_RE = re.compile(r"\b(first|earliest)\b", re.IGNORECASE)
_LAST_RE = re.compile(r"\b(last|latest|final)\b", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "how",
        "many",
        "long",
        "much",
        "time",
        "times",
        "first",
        "earliest",
        "last",
        "latest",
        "final",
        "when",
        "did",
        "does",
        "do",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "of",
        "for",
        "to",
        "show",
        "find",
        "appear",
        "appears",
        "appeared",
        "occur",
        "occurs",
        "occurred",
        "total",
        "duration",
        "count",
        "number",
    }
)


@dataclass(frozen=True, slots=True)
class KnownEntityEntry:
    """In-memory entity entry compiled for < 5 ms rule matching."""

    entity_id: UUID
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MatchedEntity:
    """Entity matched by the rule router."""

    entity_id: UUID
    name: str
    matched_term: str


@dataclass(frozen=True, slots=True)
class RuleRouteResult:
    """Result of the < 5 ms fast rule router."""

    route_kind: RouteKind
    matched_rule: str | None
    quoted_phrases: tuple[str, ...] = ()
    matched_entities: tuple[MatchedEntity, ...] = ()
    extremum: Literal["first", "last"] | None = None
    sql_template: str | None = None
    sql_params: dict[str, Any] = field(default_factory=dict)
    bypass_llm_planner: bool = False
    latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class RuleExecutionResult:
    """Structured output from executing a parameterized SQL rule template."""

    route_kind: RouteKind
    sql_template: str
    count: int | None = None
    total_duration_ms: int | None = None
    hits: list[dict[str, Any]] = field(default_factory=list)


def _extract_quoted_phrases(query: str) -> tuple[str, ...]:
    phrases: list[str] = []
    for match in _QUOTED_RE.finditer(query):
        phrase = next((g for g in match.groups() if g is not None), "").strip()
        if phrase:
            phrases.append(phrase)
    return tuple(phrases)


def _extract_keyword_filter(query: str, matched_terms: Sequence[str]) -> str:
    cleaned = _QUOTED_RE.sub(" ", query)
    for term in matched_terms:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", " ", cleaned, flags=re.IGNORECASE)
    tokens = [
        tok
        for tok in re.findall(r"[^\W_]+", cleaned.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    ]
    return " ".join(tokens)


class RuleRouter:
    """Sub-5 ms regex and entity-dictionary router for structured SQL fast paths."""

    def __init__(self, known_entities: Sequence[KnownEntityEntry] = ()) -> None:
        self._entities: list[tuple[KnownEntityEntry, str, re.Pattern[str]]] = []
        self.set_known_entities(known_entities)

    def set_known_entities(self, known_entities: Sequence[KnownEntityEntry]) -> None:
        compiled: list[tuple[KnownEntityEntry, str, re.Pattern[str]]] = []
        for entry in known_entities:
            terms = [entry.name, *entry.aliases]
            seen: set[str] = set()
            for term in terms:
                clean = term.strip()
                if len(clean) < 2 or clean.lower() in seen:
                    continue
                seen.add(clean.lower())
                pattern = re.compile(rf"(?<!\w){re.escape(clean)}(?!\w)", re.IGNORECASE)
                compiled.append((entry, clean, pattern))
        # Match longest names/aliases first to avoid partial shadowing
        compiled.sort(key=lambda item: len(item[1]), reverse=True)
        self._entities = compiled

    def match_entities(self, query: str) -> tuple[MatchedEntity, ...]:
        if not self._entities or not query.strip():
            return ()
        matched: list[MatchedEntity] = []
        seen_ids: set[UUID] = set()
        for entry, term, pattern in self._entities:
            if entry.entity_id in seen_ids:
                continue
            if pattern.search(query):
                seen_ids.add(entry.entity_id)
                matched.append(
                    MatchedEntity(
                        entity_id=entry.entity_id,
                        name=entry.name,
                        matched_term=term,
                    )
                )
        return tuple(matched)

    def route(
        self,
        query: str,
        *,
        library_id: UUID | None = None,
        video_id: UUID | None = None,
    ) -> RuleRouteResult:
        """Classify query in < 5 ms using regex rules and known-entity matching."""
        t0 = time.perf_counter()
        q = query.strip()
        quoted = _extract_quoted_phrases(q)
        entities = self.match_entities(q)

        base_params: dict[str, Any] = {
            "library_id": str(library_id) if library_id is not None else None,
            "video_id": str(video_id) if video_id is not None else None,
            "quoted_phrases": list(quoted),
            "entity_ids": [str(e.entity_id) for e in entities],
        }

        if _HOW_MANY_RE.search(q):
            kw = _extract_keyword_filter(q, [e.matched_term for e in entities])
            base_params["keyword_query"] = kw
            return RuleRouteResult(
                route_kind="aggregate_count",
                matched_rule="how_many",
                quoted_phrases=quoted,
                matched_entities=entities,
                sql_template="count_matching_spans",
                sql_params=base_params,
                bypass_llm_planner=bool(quoted or entities),
                latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        if _HOW_LONG_RE.search(q):
            kw = _extract_keyword_filter(q, [e.matched_term for e in entities])
            base_params["keyword_query"] = kw
            return RuleRouteResult(
                route_kind="duration_query",
                matched_rule="how_long",
                quoted_phrases=quoted,
                matched_entities=entities,
                sql_template="sum_matching_span_duration",
                sql_params=base_params,
                bypass_llm_planner=bool(quoted or entities),
                latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        if _FIRST_RE.search(q):
            kw = _extract_keyword_filter(q, [e.matched_term for e in entities])
            base_params["keyword_query"] = kw
            return RuleRouteResult(
                route_kind="temporal_extremum",
                matched_rule="first_occurrence",
                quoted_phrases=quoted,
                matched_entities=entities,
                extremum="first",
                sql_template="extremum_span_asc",
                sql_params=base_params,
                bypass_llm_planner=bool(quoted or entities),
                latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        if _LAST_RE.search(q):
            kw = _extract_keyword_filter(q, [e.matched_term for e in entities])
            base_params["keyword_query"] = kw
            return RuleRouteResult(
                route_kind="temporal_extremum",
                matched_rule="last_occurrence",
                quoted_phrases=quoted,
                matched_entities=entities,
                extremum="last",
                sql_template="extremum_span_desc",
                sql_params=base_params,
                bypass_llm_planner=bool(quoted or entities),
                latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        if quoted:
            return RuleRouteResult(
                route_kind="exact_quote",
                matched_rule="quoted_text",
                quoted_phrases=quoted,
                matched_entities=entities,
                sql_template="fts_trigram_quoted_lookup",
                sql_params=base_params,
                bypass_llm_planner=True,
                latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        if entities:
            return RuleRouteResult(
                route_kind="entity_lookup",
                matched_rule="known_entity",
                quoted_phrases=quoted,
                matched_entities=entities,
                sql_template="entity_appearances_lookup",
                sql_params=base_params,
                bypass_llm_planner=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        return RuleRouteResult(
            route_kind="hybrid",
            matched_rule=None,
            quoted_phrases=(),
            matched_entities=(),
            sql_template=None,
            sql_params=base_params,
            bypass_llm_planner=False,
            latency_ms=round((time.perf_counter() - t0) * 1000, 4),
        )


async def load_library_entities(
    session: AsyncSession,
    library_id: UUID,
) -> list[KnownEntityEntry]:
    """Load canonical entities for a library into KnownEntityEntry objects."""
    rows = list(
        (
            await session.scalars(
                select(CanonicalEntity).where(CanonicalEntity.library_id == library_id)
            )
        ).all()
    )
    return [
        KnownEntityEntry(
            entity_id=row.entity_id,
            name=row.name,
            aliases=tuple(str(a) for a in (row.aliases or []) if str(a).strip()),
        )
        for row in rows
    ]


async def execute_rule_sql(
    session: AsyncSession,
    route_result: RuleRouteResult,
    library_id: UUID,
    *,
    video_id: UUID | None = None,
    limit: int = 20,
) -> RuleExecutionResult | None:
    """Execute parameterized Postgres SQL templates for rule-routed queries."""
    if route_result.sql_template is None:
        return None

    entity_ids = [e.entity_id for e in route_result.matched_entities]
    quoted = route_result.quoted_phrases
    kw = str(route_result.sql_params.get("keyword_query") or "").strip()

    # 1) Entity appearances path
    if entity_ids and not quoted:
        stmt = (
            select(
                Appearance.video_id,
                Appearance.event_id,
                Appearance.entity_id,
                func.lower(Appearance.span).label("start_ms"),
                func.upper(Appearance.span).label("end_ms"),
                Appearance.confidence,
            )
            .join(Video, Video.id == Appearance.video_id)
            .where(Video.library_id == library_id, Appearance.entity_id.in_(entity_ids))
        )
        if video_id is not None:
            stmt = stmt.where(Appearance.video_id == video_id)
        if route_result.extremum == "last":
            stmt = stmt.order_by(func.lower(Appearance.span).desc())
        else:
            stmt = stmt.order_by(func.lower(Appearance.span).asc())

        rows = list((await session.execute(stmt)).mappings().all())
        hits: list[dict[str, Any]] = [
            {
                "video_id": str(r["video_id"]),
                "event_id": str(r["event_id"]) if r["event_id"] is not None else None,
                "entity_ids": [str(r["entity_id"])],
                "start_ms": int(r["start_ms"] or 0),
                "end_ms": int(r["end_ms"] or 0),
                "score": float(r["confidence"] or 1.0),
                "snippet": ", ".join(e.name for e in route_result.matched_entities),
            }
            for r in rows
        ]
        total_dur = sum(
            max(0, int(r["end_ms"] or 0) - int(r["start_ms"] or 0)) for r in rows
        )
        if route_result.route_kind == "temporal_extremum":
            hits = hits[:1]
        else:
            hits = hits[:limit]
        return RuleExecutionResult(
            route_kind=route_result.route_kind,
            sql_template=route_result.sql_template,
            count=len(rows),
            total_duration_ms=total_dur,
            hits=hits,
        )

    # 2) Quoted text (or keyword fallback for aggregate/extremum): FTS + trigram over transcripts/words/OCR
    phrase = quoted[0] if quoted else kw
    if not phrase:
        return None

    hits_accum: list[dict[str, Any]] = []
    like_pattern = f"%{phrase}%"

    seg_stmt = (
        select(
            TranscriptSegment.video_id,
            func.lower(TranscriptSegment.span).label("start_ms"),
            func.upper(TranscriptSegment.span).label("end_ms"),
            TranscriptSegment.text,
            func.ts_rank_cd(
                TranscriptSegment.text_tsv,
                func.plainto_tsquery("simple", phrase),
            ).label("rank"),
        )
        .join(Video, Video.id == TranscriptSegment.video_id)
        .where(
            Video.library_id == library_id,
            (
                TranscriptSegment.text_tsv.op("@@")(func.plainto_tsquery("simple", phrase))
                | TranscriptSegment.text.ilike(like_pattern)
            ),
        )
    )
    if video_id is not None:
        seg_stmt = seg_stmt.where(TranscriptSegment.video_id == video_id)
    if route_result.extremum == "last":
        seg_stmt = seg_stmt.order_by(func.lower(TranscriptSegment.span).desc())
    elif route_result.extremum == "first":
        seg_stmt = seg_stmt.order_by(func.lower(TranscriptSegment.span).asc())
    else:
        seg_stmt = seg_stmt.order_by(text("rank DESC"), func.lower(TranscriptSegment.span).asc())

    seg_rows = list((await session.execute(seg_stmt.limit(max(limit, 100)))).mappings().all())
    for r in seg_rows:
        hits_accum.append(
            {
                "video_id": str(r["video_id"]),
                "event_id": None,
                "entity_ids": [],
                "start_ms": int(r["start_ms"] or 0),
                "end_ms": int(r["end_ms"] or 0),
                "score": max(0.5, float(r["rank"] or 0.5)),
                "snippet": str(r["text"]),
                "source": "transcript_fts",
            }
        )

    # Also check single-word alignment table & OCR spans for exact quote matches
    if quoted:
        word_stmt = (
            select(
                Word.video_id,
                func.lower(Word.span).label("start_ms"),
                func.upper(Word.span).label("end_ms"),
                Word.text,
            )
            .join(Video, Video.id == Word.video_id)
            .where(Video.library_id == library_id, Word.text.ilike(like_pattern))
        )
        if video_id is not None:
            word_stmt = word_stmt.where(Word.video_id == video_id)
        for r in (await session.execute(word_stmt.limit(limit))).mappings().all():
            hits_accum.append(
                {
                    "video_id": str(r["video_id"]),
                    "event_id": None,
                    "entity_ids": [],
                    "start_ms": int(r["start_ms"] or 0),
                    "end_ms": int(r["end_ms"] or 0),
                    "score": 0.9,
                    "snippet": str(r["text"]),
                    "source": "word_trgm",
                }
            )

        ocr_stmt = (
            select(
                OcrSpan.video_id,
                func.lower(OcrSpan.span).label("start_ms"),
                func.upper(OcrSpan.span).label("end_ms"),
                OcrSpan.text,
            )
            .join(Video, Video.id == OcrSpan.video_id)
            .where(Video.library_id == library_id, OcrSpan.text.ilike(like_pattern))
        )
        if video_id is not None:
            ocr_stmt = ocr_stmt.where(OcrSpan.video_id == video_id)
        for r in (await session.execute(ocr_stmt.limit(limit))).mappings().all():
            hits_accum.append(
                {
                    "video_id": str(r["video_id"]),
                    "event_id": None,
                    "entity_ids": [],
                    "start_ms": int(r["start_ms"] or 0),
                    "end_ms": int(r["end_ms"] or 0),
                    "score": 0.85,
                    "snippet": str(r["text"]),
                    "source": "ocr_trgm",
                }
            )

        ev_stmt = (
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
                Event.combined_text.ilike(like_pattern),
            )
        )
        if video_id is not None:
            ev_stmt = ev_stmt.where(Event.video_id == video_id)
        for r in (await session.execute(ev_stmt.limit(limit))).mappings().all():
            hits_accum.append(
                {
                    "video_id": str(r["video_id"]),
                    "event_id": str(r["id"]),
                    "entity_ids": [],
                    "start_ms": int(r["start_ms"] or 0),
                    "end_ms": int(r["end_ms"] or 0),
                    "score": 0.8,
                    "snippet": str(r["combined_text"])[:240],
                    "source": "event_trgm",
                }
            )

    if route_result.extremum == "first":
        hits_accum.sort(key=lambda h: (h["start_ms"], h["end_ms"]))
        selected = hits_accum[:1]
    elif route_result.extremum == "last":
        hits_accum.sort(key=lambda h: (h["start_ms"], h["end_ms"]), reverse=True)
        selected = hits_accum[:1]
    else:
        hits_accum.sort(key=lambda h: h["score"], reverse=True)
        selected = hits_accum[:limit]

    total_dur = sum(max(0, h["end_ms"] - h["start_ms"]) for h in hits_accum)
    return RuleExecutionResult(
        route_kind=route_result.route_kind,
        sql_template=route_result.sql_template,
        count=len(hits_accum),
        total_duration_ms=total_dur,
        hits=selected,
    )


__all__ = [
    "KnownEntityEntry",
    "MatchedEntity",
    "RuleExecutionResult",
    "RuleRouteResult",
    "RuleRouter",
    "execute_rule_sql",
    "load_library_entities",
]
