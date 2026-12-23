"""Search two ordered observations in one permitted recording at a time."""

from typing import Literal, Self
from uuid import UUID

import numpy as np
from fastapi import Depends, HTTPException
from pydantic import Field, model_validator
from sqlalchemy import select

from indexer.api.deps import latest_revision, library, require, transaction, within
from indexer.db import tables as t
from indexer.domain.types import ID, Contract
from indexer.providers.local import enabled
from indexer.search import explain
from indexer.search.cues import subtitle_rows
from indexer.search.sequence import Event, frame_events, ordered_pairs
from indexer.search.sources import reviewed_pages, snapshot
from indexer.search.track_ids import reference
from indexer.telemetry import tracked

from .similar import question_vector, visual_batch
from .tracks import matches


class Step(Contract):
    channel: Literal["frame", "subtitle", "ocr", "mask", "object", "sound", "face", "voice"]
    query: ID = Field(max_length=160)

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.channel in ("voice", "face"):
            if len(self.query) > 64:
                raise ValueError("Use a recording-local name or track number")
            reference(self.query, self.channel)
        return self

    @property
    def selector(self):
        if self.channel in ("voice", "face"):
            parsed = reference(self.query, self.channel)
            if parsed:
                return parsed[1]
        return self.query

    @property
    def number(self):
        value = self.selector
        return value if isinstance(value, int) else None


class Sequence(Contract):
    first: Step
    then: Step
    video_id: UUID | None = None
    gap_ms: int = Field(default=15000, ge=0, le=60000)


@tracked
async def page_events(db, user, page, generation, steps, vectors):
    """Read each channel only for revisions authorized for both search and playback."""
    events: dict[UUID, list[list[Event]]] = {row.id: [[], []] for row in page}
    terms = {i: s.query.casefold() for i, s in enumerate(steps) if s.channel == "subtitle"}
    partial = False
    if terms:
        async for cue in subtitle_rows(db, user, generation, list(events)):
            folded = cue.text.casefold()
            for i, term in terms.items():
                if term in folded:
                    events[cue.revision_id][i].append(
                        Event(cue.start_ms, cue.end_ms, 1, str(cue.revision_id), cue.text)
                    )
    frames = []
    for i, step in enumerate(steps):
        if step.channel == "frame":
            frames.append(i)
        elif step.channel != "subtitle":
            for row in page:
                result = await matches(
                    db,
                    user,
                    step.channel,
                    video_ids=[row.video],
                    selector=step.selector,
                    exact_name=step.channel in ("voice", "face") and isinstance(step.selector, str),
                    limit=1000,
                )
                partial |= result["more"]
                events[row.id][i] = [
                    Event(x["start_ms"], x["end_ms"], 1, str(row.id), x["label"])
                    for x in result["items"]
                ]
    if frames:
        eligible = [
            rev for rev, pair in events.items() if all(pair[i] for i in range(2) if i not in frames)
        ]
        if eligible:
            scores = await visual_batch(db, user, eligible, vectors)
            for rev in eligible:
                if not scores.get(rev):
                    partial = True
                    continue
                for i, hits in zip(frames, frame_events(str(rev), scores[rev])):
                    events[rev][i] = hits
    return events, partial


@library.post("/search/sequence")
async def sequence(body: Sequence, user=Depends(require("read")), db=Depends(transaction)):
    steps = [body.first, body.then]
    descriptions = [step.query for step in steps if step.channel == "frame"]
    if descriptions and not enabled():
        raise HTTPException(503, "Visual encoder unavailable")
    if len(descriptions) == 2 and descriptions[0].casefold() == descriptions[1].casefold():
        raise HTTPException(422, "Use distinct scene descriptions")
    vectors = [await question_vector(q) for q in descriptions]
    matrix = np.stack(vectors, axis=1) if vectors else None
    generation = await snapshot(db, user)
    r, v = t.revisions.c, t.sources.c
    query = (
        select(r.id, v.id.label("video"), v.title, r.duration_ms)
        .join(t.sources, v.id == r.video_id)
        .where(latest_revision(user), within(t.sources, user), v.state == "published")
        .order_by(v.created_at.desc(), v.id)
    )
    if body.video_id:
        query = query.where(v.id == body.video_id)
    items: list[dict] = []
    partial = False
    if not generation:
        return {"items": [], "partial": True, "visual": bool(vectors)}
    async for page in reviewed_pages(db, user, query, generation):
        events, incomplete = await page_events(db, user, page, generation, steps, matrix)
        partial |= incomplete
        for row in page:
            items.extend(recording_hits(body, row, events[row.id]))
        # Preserve source order for ties without retaining all earlier pages.
        items.sort(key=lambda x: -x["weight"])
        del items[24:]
    for hit in items:
        hit["explanation"] = explain.ordered(hit, body.first.channel, body.then.channel)
    return {"items": items, "partial": partial, "visual": bool(vectors)}


def recording_hits(body, row, results):
    if not all(results):
        return
    candidates = ordered_pairs(results[0], results[1], body.gap_ms)
    selected: list[tuple[int, int]] = []
    for a, b in sorted(candidates, key=lambda pair: -(pair[0].score + pair[1].score)):
        if any(a.start < end and start < b.end for start, end in selected):
            continue
        selected.append((a.start, b.end))
        yield {
            "video_id": row.video,
            "title": row.title,
            "start_ms": a.start,
            "clip_start_ms": max(0, a.start - 1000),
            "match_end_ms": b.end,
            "end_ms": min(row.duration_ms, b.end + 1500),
            "first": {
                "at": a.start,
                "score": a.score,
                "label": a.label or body.first.query,
            },
            "then": {"at": b.start, "score": b.score, "label": b.label or body.then.query},
            "gap_ms": b.start - a.end,
            "weight": a.score + b.score,
        }
        if len(selected) == 5:
            break
