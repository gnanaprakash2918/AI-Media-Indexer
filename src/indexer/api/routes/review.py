import asyncio
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Response
from pydantic import Field
from sqlalchemy import func, select

from indexer.api.deps import library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media.decode import frames
from indexer.media.refine import transitions
from indexer.policy.decide import decide
from indexer.storage import store
from indexer.worker.scheduler import digest, event


def inspect_video(row, at_ms, direction):
    # The sole enabled rendition is a reviewed 14-second synthetic scene.
    if row.size > 16 * 1024**2 or row.duration_ms > 60000:
        raise HTTPException(413)
    with TemporaryDirectory() as scratch, ExitStack() as cleanup:
        path = Path(scratch) / "preview.mp4"
        path.write_bytes(store().read_range(row.object_ref, 0, row.size, row.version))
        start = max(0, at_ms - 2000)
        end = min(row.duration_ms, at_ms + 2000)
        if not start <= at_ms < end:
            raise HTTPException(422)
        decoded = frames(path, start, end, allowed=(0, row.duration_ms))
        cleanup.callback(decoded.close)
        if direction == "refine":
            samples = (
                (time, frame.to_ndarray(format="rgb24")[:, :, 2].mean() > 100)
                for time, frame in decoded
            )
            return {
                "brackets": [
                    {
                        "lower": int(lo) if lo is not None else None,
                        "upper": int(hi),
                        "present": present,
                    }
                    for lo, hi, present in transitions(samples)
                ]
            }
        previous = None
        for time, frame in decoded:
            item = {
                "pts": str(frame.pts),
                "elapsed_ms": int(time),
                "tb_num": frame.time_base.numerator,
                "tb_den": frame.time_base.denominator,
            }
            if time < at_ms:
                previous = item
            elif direction == "previous":
                break
            elif time > at_ms or direction == "at-or-after":
                return item
        if previous and direction == "previous":
            return previous
        raise HTTPException(404)


@library.get("/videos/{video_id}/frame")
async def frame(
    video_id: UUID,
    at_ms: int,
    direction: Literal["previous", "next", "at-or-after", "refine"],
    user=Depends(require("read")),
    db=Depends(transaction),
):
    row = (
        await db.execute(
            select(t.renditions, t.revisions.c.duration_ms)
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(within(t.renditions, user), t.revisions.c.video_id == video_id)
        )
    ).first()
    if not row or not await decide(db, user, row.revision_id, "playback", None, user["epoch"]):
        raise HTTPException(404)
    return await asyncio.to_thread(inspect_video, row, at_ms, direction)
