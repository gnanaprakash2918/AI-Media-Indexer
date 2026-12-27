"""Seekable chapters, events and sampled frames in the reviewed presentation clock."""

from itertools import pairwise
from typing import Literal
from uuid import UUID

from fastapi import Depends, Header, HTTPException
from pydantic import Field
from sqlalchemy import func, select

from indexer.api.deps import latest_revision, library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media.boundaries import VERSION, regroup
from indexer.policy.decide import decide_many
from indexer.search.coverage import active_cues
from indexer.search.sources import snapshot
from indexer.worker.scheduler import digest
from indexer.worker.scheduler import event as log_event


def edit_edges(chapter, edges, action, at):
    if action == "reset" and at is None:
        return None
    if at is not None and chapter.start_ms < at < chapter.end_ms:
        if action == "split" and at not in edges and len(edges) < 3000:
            return sorted([*edges, at])
        if action == "merge" and at in edges:
            return [edge for edge in edges if edge != at]
    raise HTTPException(422, "Choose an interior point to split or an existing boundary to merge")


async def visible_source(video_id, user, db):
    generation = await snapshot(db, user)
    r, v = t.revisions.c, t.sources.c
    source = (
        await db.execute(
            select(r.id, r.duration_ms)
            .join(t.sources, r.video_id == v.id)
            .where(
                latest_revision(user),
                within(t.sources, user),
                v.id == video_id,
                v.state == "published",
            )
        )
    ).one_or_none()
    if (
        not source
        or not generation
        or not await decide_many(
            db, user, [source.id], ("search", "playback"), generation, user["epoch"]
        )
    ):
        raise HTTPException(404)
    return source, generation


@library.get("/videos/{video_id}/summary")
async def summary(video_id: UUID, user=Depends(require("read")), db=Depends(transaction)):
    """Pick one informative corrected quote per time band. Preserve exact citations."""
    source, generation = await visible_source(video_id, user, db)
    o = t.observations.c
    cues = (
        active_cues(user, source.id)
        .order_by(None)
        .add_columns(o.start_ms, o.end_ms, o.language)
        .where(o.start_ms >= 0, o.end_ms > o.start_ms, o.end_ms <= source.duration_ms)
        .subquery()
    )
    c = cues.c
    band = c.start_ms // max(1, (source.duration_ms + 7) // 8)
    rank = func.row_number().over(
        partition_by=band, order_by=(func.length(c.text).desc(), c.start_ms, c.id)
    )
    picks = (
        select(
            c.id,
            c.version,
            c.start_ms,
            c.end_ms,
            c.language,
            func.left(c.text, 240).label("text"),
            rank.label("priority"),
        )
        .where(func.btrim(c.text) != "")
        .subquery()
    )
    p = picks.c
    citations = (
        (
            await db.execute(
                select(p.id, p.version, p.start_ms, p.end_ms, p.language, p.text)
                .where(p.priority == 1)
                .order_by(p.start_ms, p.id)
            )
        )
        .mappings()
        .all()
    )
    return {
        "method": "transcript_extract",
        "generation": generation,
        "revision_id": source.id,
        "summary": " … ".join(row.text for row in citations) or None,
        "citations": citations,
    }


@library.get("/videos/{video_id}/hierarchy")
async def hierarchy(
    video_id: UUID, at_ms: int = 0, user=Depends(require("read")), db=Depends(transaction)
):
    source, generation = await visible_source(video_id, user, db)
    s = t.segments.c
    if not 0 <= at_ms < source.duration_ms:
        raise HTTPException(422, "Select a time in the recording")
    base = select(s.id, s.start_ms, s.end_ms).where(
        within(t.segments, user),
        s.revision_id == source.id,
        s.segmentation_version.startswith(VERSION + "/"),
    )
    chapters = (
        (await db.execute(base.where(s.level == "chapter").order_by(s.start_ms))).mappings().all()
    )
    current = next((c for c in chapters if c.start_ms <= at_ms < c.end_ms), None)
    result = {
        "generation": generation,
        "revision_id": source.id,
        "epoch": user["epoch"],
        "version": 0,
        "edited": False,
        "chapters": chapters,
        "chapter_id": current.id if current else None,
        "events": [],
    }
    if not current:
        return result
    events = (
        (
            await db.execute(
                base.where(s.level == "event", s.parent_id == current.id).order_by(s.start_ms)
            )
        )
        .mappings()
        .all()
    )
    frames = (
        select(s.start_ms)
        .where(
            within(t.segments, user),
            s.revision_id == source.id,
            s.level == "keyframe",
            s.parent_id.in_([record.id for record in events]),
        )
        .order_by(s.start_ms)
    )
    c = t.corrections.c
    revisions = (
        select(c.new_revision, c.patch)
        .where(
            within(t.corrections, user), c.target_ref == source.id, c.action == "event_boundaries"
        )
        .order_by(c.new_revision.desc())
    )
    last = (await db.execute(revisions.limit(1))).first()
    edges = None
    reviews = {}
    if last:
        result["version"] = last.new_revision
        latest = (
            await db.execute(revisions.where(c.patch["chapter"].astext == str(current.id)).limit(1))
        ).first()
        if latest:
            edges = latest.patch["edges"]
            reviews = latest.patch.get("reviews", {})
            result["edited"] = edges is not None
    if edges is None:
        edges = [item.start_ms for item in events[1:]]
    intervals = regroup(current, events, edges, list((await db.execute(frames)).scalars()))
    for interval in intervals:
        key = f"{interval['start_ms']}/{interval['end_ms']}"
        if key in reviews:
            interval["review"] = reviews[key]
    # Use the current corrected text, never a snapshot of a superseded cue.
    o = t.observations.c
    captions = (
        active_cues(user, source.id)
        .add_columns(o.start_ms, o.end_ms)
        .where(o.end_ms > current.start_ms, o.start_ms < current.end_ms)
    )
    index = 0
    async with db.stream(captions) as stream:
        async for cue in stream:
            while index < len(intervals) and intervals[index]["start_ms"] < cue.end_ms:
                if intervals[index]["end_ms"] > cue.start_ms:
                    intervals[index]["excerpt"] = cue.text[:160]
                index += 1
            if index >= len(intervals):
                break
    result["events"] = intervals
    return result


class OutlineVersion(Contract):
    generation: UUID
    chapter_id: UUID
    chapter_start_ms: int = Field(ge=0, strict=True)
    epoch: int = Field(ge=0, strict=True)
    version: int = Field(ge=0, strict=True)


class BoundaryChange(OutlineVersion):
    action: Literal["split", "merge", "reset"]
    at_ms: int | None = Field(default=None, ge=0, strict=True)


class EventEdit(OutlineVersion):
    video_id: UUID
    start_ms: int | None = Field(default=None, ge=0, strict=True)
    end_ms: int | None = Field(default=None, ge=0, strict=True)
    caption: str | None = Field(default=None, max_length=1000)
    ocr_text: str | None = Field(default=None, max_length=1000)


def edit_event(events, event_id, body, edges, reviews):
    index = next((i for i, row in enumerate(events) if row["id"] == event_id), None)
    if index is None:
        raise HTTPException(404)
    row = events[index]
    start = row["start_ms"] if body.start_ms is None else body.start_ms
    end = row["end_ms"] if body.end_ms is None else body.end_ms
    if (
        start >= end
        or (index == 0 and start != row["start_ms"])
        or (index == len(edges) and end != row["end_ms"])
        or (index and start <= events[index - 1]["start_ms"])
        or (index < len(edges) and end >= events[index + 1]["end_ms"])
    ):
        raise HTTPException(422, "Keep the chapter bounds and a positive duration for every event")
    if index:
        edges[index - 1] = start
    if index < len(edges):
        edges[index] = end
    review = dict(row.get("review", {}))
    for field in ("caption", "ocr_text"):
        if field in body.model_fields_set:
            value = getattr(body, field)
            if value and value.strip():
                review[field] = value.strip()
            else:
                review.pop(field, None)
    if (start, end) == (row["start_ms"], row["end_ms"]) and review == row.get("review", {}):
        raise HTTPException(422, "Change a boundary, caption or OCR text")
    reviews[f"{start}/{end}"] = review


@library.patch("/events/{event_id}", status_code=204)
async def patch_event(
    event_id: UUID,
    body: EventEdit,
    idempotency_key: UUID = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    await apply_change(body.video_id, body, idempotency_key, user, db, event_id)


@library.post("/videos/{video_id}/hierarchy", status_code=204)
async def correct_outline(
    video_id: UUID,
    body: BoundaryChange,
    idempotency_key: UUID = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    await apply_change(video_id, body, idempotency_key, user, db)


async def apply_change(video_id, body, idempotency_key, user, db, event_id=None):
    if body.epoch != user["epoch"]:
        raise HTTPException(409)
    # Edit permission serializes mutations under the library lock. The same
    # visibility and latest-revision checks apply to both reads and writes.
    view = await hierarchy(video_id, body.chapter_start_ms, user, db)
    if view["chapter_id"] != body.chapter_id:
        raise HTTPException(409)
    chapter = next(row for row in view["chapters"] if row.id == body.chapter_id)
    if chapter.start_ms != body.chapter_start_ms:
        raise HTTPException(409)
    signature = (
        digest([str(video_id), body.model_dump(mode="json")])
        if event_id is None
        else digest([str(event_id), body.model_dump(mode="json", exclude_unset=True)])
    )
    key = f"outline/{user['library_id']}/{idempotency_key}"
    c = t.corrections.c
    prior = await db.scalar(
        select(c.patch).where(
            within(t.corrections, user), c.actor == user["principal_id"], c.idempotency_key == key
        )
    )
    if prior:
        if prior.get("digest") != signature:
            raise HTTPException(409)
        return
    if body.generation != view["generation"] or body.version != view["version"]:
        raise HTTPException(409)
    events = view["events"]
    edges = [item["start_ms"] for item in events[1:]]
    reviews = {f"{e['start_ms']}/{e['end_ms']}": e["review"] for e in events if e.get("review")}
    if event_id is None:
        edges = edit_edges(chapter, edges, body.action, body.at_ms)
    else:
        edit_event(events, event_id, body, edges, reviews)
    # An annotation belongs to a precise interval. Never copy it into a new
    # split, a merged interval, or the raw transcript and OCR evidence.
    retained = {}
    if edges is not None:
        for a, b in pairwise([chapter.start_ms, *edges, chapter.end_ms]):
            key_range = f"{a}/{b}"
            if reviews.get(key_range):
                retained[key_range] = reviews[key_range]
    await db.execute(
        t.corrections.insert().values(
            **scope(user),
            target_ref=view["revision_id"],
            actor=user["principal_id"],
            expected_revision=body.version,
            new_revision=body.version + 1,
            action="event_boundaries",
            reason_code=body.action if event_id is None else "edit",
            idempotency_key=key,
            patch={
                "digest": signature,
                "chapter": str(chapter.id),
                "edges": edges,
                "reviews": retained,
            },
        )
    )
    await log_event(db, user, "timeline.corrected", video_id)
