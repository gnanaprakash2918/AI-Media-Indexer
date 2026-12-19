import asyncio
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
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
from indexer.providers.local import enabled, rank
from indexer.storage import store

from .search import window


class Comparison(Contract):
    query: str = Field(min_length=1, max_length=160)
    channel: Literal["image", "subtitle"]


def sample(row):
    if row.duration_ms != 14000 or row.size > 16 * 1024**2:
        raise ValueError
    seen: dict[bytes, int] = {}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "rendition.mp4"
        path.write_bytes(store().read_range(row.object_ref, 0, row.size, row.version))
        mark = 0
        for time, frame in frames(path, 0, 14000, allowed=(0, 14000)):
            if time < mark:
                continue
            if (frame.width, frame.height) != (320, 180):
                raise ValueError
            pixels = frame.to_ndarray(format="rgb24").tobytes()
            seen.setdefault(pixels, int(time))
            mark += 1000
    return list(seen.values()), [base64.b64encode(buf).decode() for buf in seen]


async def reviewed(db, user, video):
    row = (
        await db.execute(
            select(t.renditions, t.revisions.c.duration_ms)
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(within(t.renditions, user), t.revisions.c.video_id == video)
        )
    ).one_or_none()
    if not row or row.duration_ms != 14000:
        raise HTTPException(404)
    for purpose in ("search", "process", "playback"):
        if not await decide(db, user, row.revision_id, purpose, None, user["epoch"]):
            raise HTTPException(404)
    return row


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
        times, samples = await asyncio.to_thread(sample, row)
    else:
        cues = (await window(video_id, 0, 14000, user, db))["items"]
        times = [c.start_ms for c in cues]
        samples = [c.text for c in cues]
    if not 0 < len(samples) <= 14:
        raise HTTPException(422)
    # Release policy locks before GPU work. Recheck scope, source and edits before delivery.
    await db.commit()
    try:
        result = await rank(
            {"channel": body.channel, "query": body.query, "samples": samples}, times
        )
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
            and cues != (await window(video_id, 0, 14000, actor, fresh))["items"]
        ):
            raise HTTPException(409)
    return {**result, "unique_samples": len(times), "channel": body.channel}
