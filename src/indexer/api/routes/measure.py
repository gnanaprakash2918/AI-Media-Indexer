"""Measure published observations without depending on candidate ranks or page size."""

import asyncio
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import func, select

from indexer.api.deps import latest_revision, within
from indexer.db import tables as t
from indexer.policy.tracks import approved_purposes
from indexer.search import track_labels
from indexer.search import track_queries as tracks
from indexer.search.aggregate import Intervals
from indexer.search.cues import projected_text
from indexer.search.sources import reviewed_pages, snapshot


def eligible(user, filters, channel, generation):
    v, r = t.sources.c, t.revisions.c
    if channel == "subtitle":
        o, p = t.observations.c, t.publications.c
        available = (
            select(o.revision_id)
            .join(t.publications, p.partition_id == o.partition_id)
            .where(
                within(t.observations, user),
                within(t.publications, user),
                p.generation_id == generation,
                o.channel == "subtitle",
            )
        )
        if filters.language:
            available = available.where(o.language == filters.language)
        sources = (
            select(r.id)
            .join(t.sources, r.video_id == v.id)
            .where(
                latest_revision(user),
                within(t.sources, user),
                v.state == "published",
                r.id.in_(available),
            )
        )
    else:
        j = t.jobs.c
        sources = tracks.recordings(user, channel).where(
            r.id.in_(
                select(j.revision_id).where(
                    within(t.jobs, user),
                    j.epoch == user["epoch"],
                    j.stage == channel,
                    j.state == "committed",
                )
            )
        )
    if filters.video_ids:
        sources = sources.where(v.id.in_(filters.video_ids))
    return sources.order_by(None).order_by(r.id)


def matched_spans(user, filters, plan, generation, ids):
    if plan.channel == "subtitle":
        o, p = t.observations.c, t.publications.c
        query = (
            select(o.revision_id, o.start_ms, o.end_ms)
            .join(t.publications, p.partition_id == o.partition_id)
            .where(
                within(t.observations, user),
                within(t.publications, user),
                p.generation_id == generation,
                o.revision_id.in_(ids),
                o.channel == "subtitle",
                func.lower(projected_text()).contains(plan.text.lower(), autoescape=True),
            )
        )
        if filters.language:
            query = query.where(o.language == filters.language)
        return query
    k, f = t.tracks.c, t.fragments.c
    query = (
        tracks.published_tracks(user, plan.channel)
        .join(t.fragments, f.track_id == k.id)
        .where(within(t.fragments, user), k.revision_id.in_(ids), k.state != "uncertain")
    )
    if plan.channel == "ocr":
        query = query.where(func.lower(k.label).contains(plan.text.lower(), autoescape=True))
    else:
        query = query.where(func.lower(k.label) == func.lower(plan.text))
        if plan.channel in ("face", "voice"):
            query = query.where(k.label != track_labels.original(user))
    return query.with_only_columns(k.revision_id, f.start_ms, f.end_ms, maintain_column_froms=True)


async def scan(db, user, body, plan, generation, measurements):
    r, v = t.revisions.c, t.sources.c
    query = eligible(user, body.filters, plan.channel, generation)
    async for page in reviewed_pages(db, user, query, generation):
        ids = [row.id for row in page]
        if plan.channel != "subtitle":
            approved = await approved_purposes(db, user, ids)
            ids = [key for key in ids if plan.channel in approved.get(key, ())]
        if not ids:
            continue
        spans = matched_spans(user, body.filters, plan, generation, ids).subquery()
        # A left join distinguishes an indexed recording with no matching
        # evidence from one that was never indexed for this modality.
        rows = (
            select(
                r.id,
                r.video_id.label("video"),
                v.title,
                r.duration_ms,
                spans.c.start_ms,
                spans.c.end_ms,
            )
            .join(t.sources, r.video_id == v.id)
            .outerjoin(spans, spans.c.revision_id == r.id)
            .where(within(t.sources, user), within(t.revisions, user), r.id.in_(ids))
            .order_by(r.id, spans.c.start_ms, spans.c.end_ms)
            .execution_options(yield_per=512)
        )
        previous = None
        async with db.stream(rows) as stream:
            async for row in stream:
                if row.id != previous:
                    measurements.source(row)
                    previous = row.id
                if row.start_ms is not None:
                    measurements.add(row.start_ms, row.end_ms)


async def measure(db, user, body, plan):
    filters = body.filters
    if (
        filters.track_id
        or filters.group_id
        or (filters.channels and plan.channel not in filters.channels)
        or (filters.language and plan.channel != "subtitle")
    ):
        raise HTTPException(422, "Select the matching channel and clear incompatible filters")
    generation = await snapshot(db, user)
    measurements = Intervals(plan.operation, body.offset, body.limit)
    if generation:
        try:
            async with asyncio.timeout(15):
                await scan(db, user, body, plan, generation, measurements)
        except (ValueError, TimeoutError):
            raise HTTPException(
                503, "Could not verify the complete timeline. Select one recording and retry."
            ) from None
    result = measurements.summary() | {"channel": plan.channel, "text": plan.text}
    return {
        "run_id": uuid4(),
        "items": [],
        "citations": [],
        "answer": None,
        "measure": result,
        "state": "complete" if result["recordings"] else "unavailable",
        "snapshot": generation,
        "epoch": str(user["epoch"]),
        "coverage": {"complete_for_indexed_scope": bool(result["recordings"])},
    }
