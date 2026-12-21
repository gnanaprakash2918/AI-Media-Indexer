"""Seekable chapters, events and sampled frames in the reviewed presentation clock."""

from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy import select

from indexer.api.deps import latest_revision, library, require, transaction, within
from indexer.db import tables as t
from indexer.media.boundaries import VERSION
from indexer.policy.decide import decide_many
from indexer.search.coverage import active_cues

from .search import snapshot


@library.get("/videos/{video_id}/hierarchy")
async def hierarchy(
    video_id: UUID, at_ms: int = 0, user=Depends(require("read")), db=Depends(transaction)
):
    generation = await snapshot(db, user)
    r, v, s = t.revisions.c, t.sources.c, t.segments.c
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
    items: dict[UUID, dict] = {
        event.id: dict(event, keyframes=[], excerpt=None) for event in events
    }
    frames = (
        select(s.parent_id, s.start_ms)
        .where(
            within(t.segments, user),
            s.revision_id == source.id,
            s.level == "keyframe",
            s.parent_id.in_(list(items)),
        )
        .order_by(s.start_ms)
    )
    for parent, ms in await db.execute(frames):
        items[parent]["keyframes"].append(ms)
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
            while index < len(events) and events[index].start_ms < cue.end_ms:
                event = events[index]
                if event.end_ms > cue.start_ms:
                    items[event.id]["excerpt"] = cue.text[:160]
                index += 1
            if index >= len(events):
                break
    result["events"] = list(items.values())
    return result
