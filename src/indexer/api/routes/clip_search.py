"""Rank reviewed video windows and check the query against ordered frames."""

import asyncio
import math
from contextlib import aclosing, closing
from itertools import batched
from typing import NamedTuple
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select

from indexer.api.deps import latest_revision, library, require, transaction, within
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.providers import clips
from indexer.providers.grounding import AGENT_LOCK
from indexer.providers.local import enabled, image_space, unpack
from indexer.search import explain
from indexer.search.sources import reviewed_pages, snapshot
from indexer.search.timeline import timelines

from . import search_pages as pages
from .agent import renew
from .review import playback_path
from .similar import FrameQuery, question_vector, reviewed

LIMIT = 8


class Hit(NamedTuple):
    video: UUID
    revision: UUID
    title: str
    duration: int
    start: int
    similarity: float
    scene: UUID | None = None


def order(row):
    return -row.similarity, row.video, row.start


def shortlist(rows, depth=None):
    """Keep the best window per event, then backfill unused review slots."""
    depth = depth or LIMIT
    seen = set()
    leaders, repeats = [], []
    for hit in sorted(rows, key=order):
        if hit.scene is not None and hit.scene in seen:
            repeats.append(hit)
        else:
            leaders.append(hit)
            seen.add(hit.scene)
            if len(leaders) == depth:
                break
    return (leaders + repeats)[:depth]


async def candidates(db, user, generation, video, key, vector, frame_vector=None, *, depth=None):
    depth = depth or LIMIT
    r, s, b = t.revisions.c, t.sources.c, t.frame_batches.c
    statement = (
        select(r.id, r.video_id, r.duration_ms, s.title)
        .join(t.sources, r.video_id == s.id)
        .where(
            within(t.sources, user),
            latest_revision(user),
            s.state == "published",
            select(t.renditions.c.id)
            .where(
                within(t.renditions, user),
                t.renditions.c.revision_id == r.id,
                t.renditions.c.mime.like("video/%"),
            )
            .exists(),
        )
    )
    if video is not None:
        statement = statement.where(r.video_id == video)
    space = clips.space(key)
    spaces = [space, image_space()] if frame_vector is not None else [space]
    selected: list[Hit] = []
    best_frame: Hit | None = None
    total = missing = 0
    async for page in reviewed_pages(db, user, statement, generation):
        by_id = {row.id: row for row in page}
        outlines = await timelines(db, user, by_id) if settings.hybrid_retrieval else {}
        counted = {i: 0 for i in by_id}
        frames: dict[UUID, Hit] = {}
        query = (
            select(b.revision_id, b.times_ms, b.embeddings, b.space)
            .where(within(t.frame_batches, user), b.revision_id.in_(by_id), b.space.in_(spaces))
            .order_by(b.revision_id, b.ordinal)
            .execution_options(yield_per=64)
        )
        async with db.stream(query) as batches:
            async for batch in batches:
                row = by_id[batch.revision_id]
                clip = batch.space == space
                scores = unpack(batch.embeddings, len(batch.times_ms)) @ (
                    vector if clip else frame_vector
                )
                for ms, score in zip(batch.times_ms, scores.tolist(), strict=True):
                    if type(ms) is not int or not 0 <= ms < row.duration_ms:
                        raise ValueError("Invalid clip clock")
                    hit = Hit(row.video_id, row.id, row.title, row.duration_ms, ms, score)
                    if clip:
                        if ms != counted[row.id] * clips.STRIDE:
                            raise ValueError("Discontinuous clip index")
                        counted[row.id] += 1
                        # The middle of the actual, possibly truncated window
                        # allocates a slot only. Verify the full original clip.
                        center = ms + min(clips.WINDOW, row.duration_ms - ms) // 2
                        if (timeline := outlines.get(row.id)) and (scene := timeline.at(center)):
                            hit = hit._replace(scene=scene.id)
                        selected.append(hit)
                    elif row.id not in frames or order(hit) < order(frames[row.id]):
                        frames[row.id] = hit
                if clip:
                    selected = shortlist(selected, depth)
        for rev, count in counted.items():
            if not count:
                missing += 1
                continue
            total += count
            duration = by_id[rev].duration_ms
            if (count - 1) * clips.STRIDE + clips.WINDOW < duration or (
                count > 1 and (count - 2) * clips.STRIDE + clips.WINDOW >= duration
            ):
                raise ValueError("Incomplete clip index")
            if frame := frames.get(rev):
                # Reserve one slot for the best independent still. Center
                # the containing window on that timestamp as closely as possible.
                offset = max(
                    0,
                    min(
                        count - 1,
                        (frame.start - clips.WINDOW // 2 + clips.STRIDE // 2) // clips.STRIDE,
                    ),
                )
                if best_frame is None or order(frame) < order(best_frame):
                    best_frame = frame._replace(start=offset * clips.STRIDE)
    if best_frame and not any(
        row.revision == best_frame.revision and row.start == best_frame.start
        for row in selected[:LIMIT]
    ):
        # Reserve the same first-page slot as the window grows. Keep the
        # displaced candidate for later review and skip the promoted duplicate.
        selected = [
            hit
            for hit in selected
            if (hit.revision, hit.start) != (best_frame.revision, best_frame.start)
        ]
        selected.insert(LIMIT - 1, best_frame)
    return selected[:depth], total, missing


def review_page(body, user, generation, rows):
    start = pages.offset(body)
    end = start + LIMIT
    keys = [
        {"revision_id": hit.revision, "start_ms": hit.start, "title": hit.title} for hit in rows
    ]
    cursor = pages.continuation(
        body, user, {"snapshot": generation}, [keys], start, LIMIT, len(rows) > end
    )
    return rows[start:end], cursor


def accepted(rows, scores, start=0):
    """The reranker compares yes vs no over the full query and ordered clip."""
    clips.validate_scores(scores, len(rows))
    items: list[dict] = []
    # Gate on the full-query verdict alone. Keep a small rank contribution
    # from retrieval so a near-tie cannot erase a clear first-pass preference.
    # Cosines from different encoders are not on a common scale.
    ranked = [
        (row, 0.90 * value + 0.10 / math.sqrt(rank))
        for rank, (row, value) in enumerate(zip(rows, scores, strict=True), start + 1)
        if value > 0.5
    ]
    # Join overlapping positive windows in source order before ranking. Skipping
    # a middle window in score order can split one continuous clip in two.
    for row, value in sorted(ranked, key=lambda pair: (pair[0].video, pair[0].start)):
        end = min(row.duration, row.start + clips.WINDOW)
        if items and items[-1]["video_id"] == row.video and row.start < items[-1]["end_ms"]:
            item = items[-1]
            item["end_ms"] = item["match_end_ms"] = max(item["end_ms"], end)
            item["score"] = max(item["score"], round(value, 6))
            continue
        items.append(
            {
                "video_id": row.video,
                "title": row.title,
                "start_ms": row.start,
                "end_ms": end,
                "match_end_ms": end,
                "clip_start_ms": row.start,
                "score": round(value, 6),
            }
        )
    for item in items:
        item["explanation"] = explain.similarity(item, "clip")
    return sorted(items, key=lambda item: -item["score"])


async def recheck(db, request, user, generation, rows):
    await renew(db, request, user, generation)
    media = {}
    for row in rows:
        if row.video not in media:
            media[row.video] = await reviewed(db, user, row.video)
        if media[row.video].revision_id != row.revision:
            raise HTTPException(409)
    return media


def evidence(media, row):
    with (
        playback_path(media) as path,
        closing(clips.sample(path, row.duration, row.start)) as samples,
    ):
        at, images = next(samples)
    if at != row.start:
        raise ValueError("Clip timestamp changed")
    return images


async def verify(rows, query, request, user, generation, start=0):
    scores = []
    async with aclosing(clips.Encoder("rerank")) as model:
        for batch in batched(rows, clips.BATCH):
            if await request.is_disconnected():
                raise HTTPException(499)
            async with engine.begin() as db:
                media = await recheck(db, request, user, generation, batch)
                images = [await asyncio.to_thread(evidence, media[row.video], row) for row in batch]
            result = await model.predict({"clips": images, "queries": [query]})
            if len(result["scores"]) != len(batch):
                raise ValueError("Missing clip verdict")
            scores.extend(result["scores"])
    return accepted(rows, scores, start)


async def run(body, request, user, db, key):
    generation = await snapshot(db, user)
    if generation is None:
        raise HTTPException(409)
    # Never hold the publication lock while loading or running a GPU model.
    await db.commit()
    query = body.query.strip()
    async with aclosing(clips.Encoder(key)) as model:
        vector = clips.vectors(await model.predict({"queries": [query]}), 1)[0]
    frame_vector = None
    if enabled():
        try:
            frame_vector = await question_vector(query)
        except HTTPException as exc:
            if exc.status_code != 503:
                raise
    async with engine.begin() as fresh:
        await renew(fresh, request, user, generation)
        rows, count, missing = await candidates(
            fresh,
            user,
            generation,
            body.video_id,
            key,
            vector,
            frame_vector,
            depth=pages.offset(body) + LIMIT + 1,
        )
    rows, cursor = review_page(body, user, generation, rows)
    items = await verify(rows, query, request, user, generation, pages.offset(body))
    async with engine.begin() as fresh:
        await recheck(fresh, request, user, generation, rows)
    return {
        "items": items,
        "clip_count": count,
        "checked": len(rows),
        "next_cursor": cursor,
        "unindexed_video_count": missing,
        "model": clips.manifest()[key]["model"],
    }


@library.post("/search/clips")
async def find_clips(
    body: FrameQuery, request: Request, user=Depends(require("read")), db=Depends(transaction)
):
    key = settings.clip_model
    if not clips.allowed() or key == "off":
        raise HTTPException(503, "Clip search is disabled")
    if not body.query.strip():
        raise HTTPException(422)
    if AGENT_LOCK.locked():
        raise HTTPException(429, "Clip search is busy")
    try:
        async with AGENT_LOCK, asyncio.timeout(240):
            await clips.moments.shutdown()
            return await run(body, request, user, db, key)
    except TimeoutError:
        raise HTTPException(504, "Clip comparison timed out") from None
    except (RuntimeError, KeyError, ValueError, TypeError, OSError):
        raise HTTPException(503, "Unable to verify clips locally") from None
