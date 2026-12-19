import asyncio
import base64
from contextlib import closing
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from pydantic import Field
from sqlalchemy import select

from indexer.api.deps import current, library, require, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media.decode import frames
from indexer.policy.decide import decide
from indexer.providers.local import enabled, image_space, rank, unpack

from .review import playback_path
from .search import window


class Comparison(Contract):
    query: str = Field(min_length=1, max_length=160)
    channel: Literal["image", "subtitle"]


def sample(row):
    seen: dict[bytes, int] = {}
    with playback_path(row) as path:
        stride = max(1000, (row.duration_ms + 27) // 28)
        for start in range(0, row.duration_ms, stride):
            with closing(
                frames(
                    path, start, min(start + stride, row.duration_ms), allowed=(0, row.duration_ms)
                )
            ) as decoded:
                sample = next(decoded, None)
                if sample is None:
                    continue
                time, frame = sample
                pixels = (
                    frame.reformat(width=320, height=180, format="rgb24").to_ndarray().tobytes()
                )
                seen.setdefault(pixels, int(time))
    return list(seen.values()), [base64.b64encode(buf).decode() for buf in seen]


async def reviewed(db, user, video):
    row = (
        await db.execute(
            select(t.renditions, t.revisions.c.duration_ms)
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(within(t.renditions, user), t.revisions.c.video_id == video)
        )
    ).one_or_none()
    if not row:
        raise HTTPException(404)
    for purpose in ("search", "process", "playback"):
        if not await decide(db, user, row.revision_id, purpose, None, user["epoch"]):
            raise HTTPException(404)
    return row


async def visual_matches(db, user, revision, question):
    table = t.frame_batches
    query = (
        select(table.c.times_ms, table.c.embeddings)
        .where(within(table, user), table.c.revision_id == revision, table.c.space == image_space())
        .order_by(table.c.ordinal)
    )
    hits: list[tuple[int, float]] = []
    async for batch in await db.stream(query):
        vectors = unpack(batch.embeddings, len(batch.times_ms))
        scores = vectors @ question
        hits.extend(zip(batch.times_ms, scores.tolist(), strict=True))
    return sorted(hits, key=lambda h: -h[1])


async def question_vector(query):
    try:
        return (await rank({"channel": "image", "operation": "question", "query": query}, [0]))[0]
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        raise HTTPException(503, "Local frame encoder unavailable") from None


class FrameQuery(Contract):
    query: str = Field(min_length=1, max_length=160)


@library.post("/search/frames")
async def find_frames(body: FrameQuery, user=Depends(require("read")), db=Depends(transaction)):
    if not enabled() or not body.query.strip():
        raise HTTPException(422)
    query = await question_vector(body.query)
    candidates = (
        select(t.revisions.c.id, t.sources.c.id.label("video"), t.sources.c.title)
        .join(t.sources, t.revisions.c.video_id == t.sources.c.id)
        .where(
            within(t.revisions, user),
            t.sources.c.state == "published",
            t.revisions.c.id.in_(select(t.frame_batches.c.revision_id)),
        )
    )
    items = []
    count = 0
    for row in (await db.execute(candidates)).all():
        if not await decide(db, user, row.id, "search", None, user["epoch"]) or not await decide(
            db, user, row.id, "playback", None, user["epoch"]
        ):
            continue
        hits = await visual_matches(db, user, row.id, query)
        count += len(hits)
        taken: list[int] = []
        for ms, score in hits:
            if all(abs(ms - prev) >= 4000 for prev in taken):
                taken.append(ms)
                items.append(
                    {
                        "video_id": row.video,
                        "start_ms": ms,
                        "title": row.title,
                        "score": round(score, 4),
                    }
                )
                if len(taken) == 5:
                    break
    return {"items": sorted(items, key=lambda item: -item["score"])[:24], "frame_count": count}


@library.post("/videos/{video_id}/similar")
async def similar(
    video_id: UUID,
    body: Comparison,
    request: Request,
    user=Depends(require("read")),
    db=Depends(transaction),
):
    if not enabled() or not body.query.strip():
        raise HTTPException(404)
    row = await reviewed(db, user, video_id)
    if body.channel == "image":
        question = await question_vector(body.query)
        hits = await visual_matches(db, user, row.revision_id, question)
        if hits:
            return {
                "start_ms": hits[0][0],
                "score": round(hits[0][1], 4),
                "unique_samples": len(hits),
                "channel": "image",
                "indexed": True,
            }
        times, samples = await asyncio.to_thread(sample, row)
    else:
        cues = (await window(video_id, 0, None, user, db))["items"]
        distinct: dict[str, int] = {}
        for cue in cues:
            distinct.setdefault(cue.text, cue.start_ms)
        samples = list(distinct)
        times = list(distinct.values())
    if not samples:
        raise HTTPException(422)
    # Release policy locks before GPU work. Recheck scope, source and edits before delivery.
    await db.commit()
    try:
        results = []
        for start in range(0, len(samples), 12):
            results.append(
                await rank(
                    {
                        "channel": body.channel,
                        "query": body.query,
                        "samples": samples[start : start + 12],
                    },
                    times[start : start + 12],
                )
            )
        result = max(results, key=lambda match: match["score"])
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        raise HTTPException(503, "Local retrieval unavailable") from None
    from indexer.db.session import engine

    async with engine.begin() as fresh:
        session = await current(request, fresh)
        actor = await require("read")(library_id=user["library_id"], session=session, db=fresh)
        if actor != user or (await reviewed(fresh, actor, video_id)).id != row.id:
            raise HTTPException(404)
        if (
            body.channel == "subtitle"
            and cues != (await window(video_id, 0, None, actor, fresh))["items"]
        ):
            raise HTTPException(409)
    return {**result, "unique_samples": len(times), "channel": body.channel}
