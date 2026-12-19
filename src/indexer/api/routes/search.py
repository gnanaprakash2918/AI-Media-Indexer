from typing import Literal
from uuid import UUID, uuid4

from fastapi import Depends, HTTPException
from pydantic import Field
from sqlalchemy import Text, func, literal_column, select, true

from indexer.api.deps import library, require, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.policy.decide import decide
from indexer.search.parse import parse_subtitles

from .review import projected_revision, projected_text


class Filters(Contract):
    video_ids: tuple[UUID, ...] = ()
    channels: tuple[str, ...] = ()
    language: str | None = None


class Search(Contract):
    query: str = Field(min_length=1, max_length=4096)
    language: str = "und"
    mode: Literal["fast", "exhaustive"] = "fast"
    filters: Filters = Filters()
    limit: int = Field(default=20, ge=1, le=100)


o = t.observations.c
v = t.sources.c
r = t.revisions.c
pub = t.publications.c


async def snapshot(db, user):
    return await db.scalar(
        select(t.libraries.c.active_generation_id)
        .where(t.libraries.c.id == user["library_id"], t.libraries.c.epoch == user["epoch"])
        .with_for_update(read=True)
    )


@library.get("/videos")
async def videos(user=Depends(require("read")), db=Depends(transaction)):
    generation = await snapshot(db, user)
    rows = (
        await db.execute(
            select(v.id, v.title, r.id.label("revision"), r.duration_ms)
            .join(t.revisions, r.video_id == v.id)
            .where(within(t.sources, user), v.state == "published")
            .order_by(t.sources.c.created_at.desc())
            .limit(100)
        )
    ).all()
    items = []
    for row in rows:
        if generation and await decide(db, user, row.revision, "search", generation, user["epoch"]):
            items.append({"id": row.id, "title": row.title, "duration_ms": row.duration_ms})
    return {
        "items": items,
        "next_cursor": None,
        "snapshot": generation,
        "epoch": str(user["epoch"]),
    }


@library.post("/search")
async def search(body: Search, user=Depends(require("read")), db=Depends(transaction)):
    generation = await snapshot(db, user)
    try:
        lookup = parse_subtitles(body.query)
    except ValueError:
        raise HTTPException(422) from None
    if lookup.kind == "unsupported":
        return {
            "items": [],
            "citations": [],
            "run_id": uuid4(),
            "mode": body.mode,
            "state": "insufficient_evidence",
            "snapshot": generation,
            "epoch": str(user["epoch"]),
            "coverage": {"complete_for_indexed_scope": False},
            "next_cursor": None,
            "answer": {"state": "insufficient", "claims": [], "limitations": ["subtitle_only"]},
        }
    query = lookup.text
    quoted = lookup.kind in ("exact", "question")
    config = literal_column("'simple'", type_=Text())
    test = (
        projected_text().contains(query, autoescape=True)
        if quoted
        else func.to_tsvector(config, projected_text()).op("@@")(
            func.plainto_tsquery(config, query)
        )
        | func.lower(projected_text()).contains(query.lower(), autoescape=True)
    )
    sql = (
        select(
            t.observations,
            projected_text().label("excerpt"),
            projected_revision().label("edit_version"),
            v.id.label("video_id"),
            v.title,
            t.links.c.segment_id,
        )
        .join(t.publications, pub.partition_id == o.partition_id)
        .join(t.revisions, r.id == o.revision_id)
        .join(t.sources, v.id == r.video_id)
        .join(t.links, t.links.c.observation_id == o.id)
        .where(
            within(t.observations, user),
            pub.generation_id == generation,
            o.channel == "subtitle",
            test,
        )
    )
    filters = body.filters
    if filters.video_ids:
        sql = sql.where(v.id.in_(filters.video_ids))
    if filters.channels:
        sql = sql.where(o.channel.in_(filters.channels))
    if filters.language:
        sql = sql.where(o.language == filters.language)
    items: list[dict] = []
    citations = []
    partial = False
    async for row in await db.stream(
        sql.order_by(t.sources.c.created_at.desc(), v.id, o.start_ms, o.id)
    ):
        if not generation or not await decide(
            db, user, row.revision_id, "search", generation, user["epoch"]
        ):
            continue
        if len(items) == body.limit:
            partial = True
            break
        base = {"video_id": row.video_id, "revision_id": row.revision_id}
        span = {"start_ms": row.start_ms, "end_ms": row.end_ms}
        items.append(
            dict(
                **base,
                **span,
                id=row.id,
                segment_id=row.segment_id,
                excerpt=row.excerpt,
                edited=row.edit_version > 0,
                title=row.title,
                language=row.language,
                channel=row.channel,
                score=1,
                timing_level="cue",
                citation_ids=[row.id],
            )
        )
        citations.append(
            dict(
                **base,
                span=span,
                id=row.id,
                generation_id=generation,
                observation_ids=[row.id],
                uncertainty_ms=row.uncertainty,
                method=row.provider_key,
                channel=row.channel,
                verification_state="reviewed_edit"
                if row.edit_version
                else "automatic_transcript"
                if row.provenance == "asr"
                else "supplied_text",
            )
        )
    # Extract only from the exact, authorized result set for this request.
    answer = None
    if lookup.kind == "question":
        answer = {
            "state": "supported" if items else "insufficient",
            "claims": [
                {"text": hit["excerpt"], "citation_ids": hit["citation_ids"]} for hit in items[:1]
            ],
            "limitations": ["cue_timing", *(["partial"] if partial else [])],
        }
    return {
        "answer": answer,
        "items": items,
        "citations": citations,
        "run_id": uuid4(),
        "state": "partial" if partial else "complete",
        "mode": body.mode,
        "snapshot": generation,
        "epoch": str(user["epoch"]),
        "next_cursor": None,
        "coverage": {"complete_for_indexed_scope": not partial},
    }


@library.get("/videos/{video_id}/window")
async def window(
    video_id: UUID,
    start_ms: int = 0,
    end_ms: int | None = None,
    user=Depends(require("read")),
    db=Depends(transaction),
):
    if start_ms < 0 or (end_ms is not None and not 0 < end_ms - start_ms <= 60000):
        raise HTTPException(422)
    generation = await snapshot(db, user)
    rev = await db.scalar(select(r.id).where(within(t.revisions, user), r.video_id == video_id))
    if (
        not rev
        or not generation
        or not await decide(db, user, rev, "search", generation, user["epoch"])
    ):
        raise HTTPException(404)
    rows = await db.execute(
        select(
            o.id,
            o.start_ms,
            o.end_ms,
            projected_text().label("text"),
            projected_revision().label("version"),
            o.language,
            o.provenance,
        )
        .join(t.publications, pub.partition_id == o.partition_id)
        .where(
            pub.generation_id == generation,
            o.revision_id == rev,
            o.end_ms > start_ms,
            o.start_ms < end_ms if end_ms is not None else true(),
        )
        .order_by(o.start_ms, o.id)
    )
    return {"items": rows.mappings().all(), "snapshot": generation, "epoch": str(user["epoch"])}
