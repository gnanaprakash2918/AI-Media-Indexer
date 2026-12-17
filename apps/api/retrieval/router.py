from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db import Appearance, Entity, Event, TranscriptSegment, Video

_QUOTED_RE = re.compile(r'"([^"]+)"')
_COUNT_RE = re.compile(r"\b(how many|count|number of times)\b", re.IGNORECASE)
_FIRST_RE = re.compile(r"\b(first time|earliest|first occurrence)\b", re.IGNORECASE)
_LAST_RE = re.compile(r"\b(last time|latest|final occurrence)\b", re.IGNORECASE)
_BEFORE_RE = re.compile(r"(.+?)\s+\bbefore\b\s+(.+)", re.IGNORECASE)
_AFTER_RE = re.compile(r"(.+?)\s+\bafter\b\s+(.+)", re.IGNORECASE)
_WITHIN_RE = re.compile(r"(.+?)\s+\bwithin\s+(\d+)\s*(?:s|sec|seconds?)\s+(?:of\s+)?(.+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RuleRouteResult:
    """Deterministic routing metadata derived before vector retrieval."""

    route_kind: str  # semantic | exact_quote | count | first | last | temporal
    quoted_phrases: tuple[str, ...] = ()
    matched_entities: list[tuple[uuid.UUID, str]] = field(default_factory=list)
    temporal_op: str | None = None  # before | after | within
    within_ms: int | None = None
    clause_a: str | None = None
    clause_b: str | None = None
    aggregate_mode: str | None = None  # count | first | last


async def route_query(
    query: str,
    session: AsyncSession,
    *,
    video_ids: list[uuid.UUID] | None = None,
) -> RuleRouteResult:
    """Route exact quotes, entity names, counts, and temporal operators deterministically."""
    clean = query.strip()
    quoted = tuple(m.strip() for m in _QUOTED_RE.findall(clean) if m.strip())

    # Match known named entities in query text
    lower_q = clean.lower()
    ent_rows = (
        await session.scalars(select(Entity).where(Entity.is_named.is_(True)))
    ).all()
    matched_entities = [
        (e.id, e.name) for e in ent_rows if e.name.lower() in lower_q
    ]

    agg: str | None = None
    if _COUNT_RE.search(clean):
        agg = "count"
    elif _FIRST_RE.search(clean):
        agg = "first"
    elif _LAST_RE.search(clean):
        agg = "last"

    temporal_op: str | None = None
    within_ms: int | None = None
    clause_a: str | None = None
    clause_b: str | None = None

    if m := _WITHIN_RE.match(clean):
        temporal_op = "within"
        clause_a = m.group(1).strip()
        within_ms = int(m.group(2)) * 1000
        clause_b = m.group(3).strip()
    elif m := _BEFORE_RE.match(clean):
        temporal_op = "before"
        clause_a = m.group(1).strip()
        clause_b = m.group(2).strip()
    elif m := _AFTER_RE.match(clean):
        temporal_op = "after"
        clause_a = m.group(1).strip()
        clause_b = m.group(2).strip()

    kind = "semantic"
    if temporal_op:
        kind = "temporal"
    elif agg:
        kind = agg
    elif quoted:
        kind = "exact_quote"

    return RuleRouteResult(
        route_kind=kind,
        quoted_phrases=quoted,
        matched_entities=matched_entities,
        temporal_op=temporal_op,
        within_ms=within_ms,
        clause_a=clause_a,
        clause_b=clause_b,
        aggregate_mode=agg,
    )


async def check_library_coverage_status(
    session: AsyncSession,
    *,
    video_ids: list[uuid.UUID] | None = None,
) -> str:
    """Distinguish fully indexed scope from pending/in-progress uploads."""
    stmt = select(Video.status)
    if video_ids:
        stmt = stmt.where(Video.id.in_(video_ids))
    statuses = list((await session.scalars(stmt)).all())
    if not statuses:
        return "empty"
    if all(s == "indexed" for s in statuses):
        return "complete"
    if any(s in {"searchable", "indexed"} for s in statuses):
        return "partial"
    return "not_indexed_yet"


async def lookup_entity_spans(
    session: AsyncSession,
    entity_ids: list[uuid.UUID],
    *,
    video_ids: list[uuid.UUID] | None = None,
) -> list[tuple[uuid.UUID, int, int, str]]:
    """Fetch authoritative Appearance spans for matched entities."""
    if not entity_ids:
        return []
    stmt = (
        select(Appearance.video_id, Appearance.start_ms, Appearance.end_ms, Entity.name)
        .join(Entity, Entity.id == Appearance.entity_id)
        .where(Appearance.entity_id.in_(entity_ids))
        .order_by(Appearance.start_ms.asc())
    )
    if video_ids:
        stmt = stmt.where(Appearance.video_id.in_(video_ids))
    rows = (await session.execute(stmt)).all()
    return [(r[0], r[1], r[2], f"Entity: {r[3]}") for r in rows]


async def lookup_exact_quote_spans(
    session: AsyncSession,
    phrases: tuple[str, ...],
    *,
    video_ids: list[uuid.UUID] | None = None,
) -> list[tuple[uuid.UUID, uuid.UUID | None, int, int, str]]:
    """Find every exact transcript or OCR occurrence of quoted strings."""
    results: list[tuple[uuid.UUID, uuid.UUID | None, int, int, str]] = []
    for phrase in phrases:
        pat = f"%{phrase}%"
        t_stmt = select(
            TranscriptSegment.video_id,
            TranscriptSegment.start_ms,
            TranscriptSegment.end_ms,
            TranscriptSegment.text,
        ).where(TranscriptSegment.text.ilike(pat))
        e_stmt = select(
            Event.video_id,
            Event.id,
            Event.start_ms,
            Event.end_ms,
            func.coalesce(Event.ocr_text, Event.caption, Event.transcript_text),
        ).where((Event.ocr_text.ilike(pat)) | (Event.transcript_text.ilike(pat)))
        if video_ids:
            t_stmt = t_stmt.where(TranscriptSegment.video_id.in_(video_ids))
            e_stmt = e_stmt.where(Event.video_id.in_(video_ids))

        for vid, s_ms, e_ms, txt in (await session.execute(t_stmt)).all():
            results.append((vid, None, s_ms, e_ms, txt))
        for vid, ev_id, s_ms, e_ms, txt in (await session.execute(e_stmt)).all():
            results.append((vid, ev_id, s_ms, e_ms, txt or phrase))
    return results
