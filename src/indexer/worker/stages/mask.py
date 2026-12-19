"""One leased, cancellable short object track. No export or protective approval."""

import asyncio
import base64
import hashlib
import io
import json

from PIL import Image
from sqlalchemy import select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.domain.errors import Conflict
from indexer.media.tracking import validate_box
from indexer.policy.tracks import permitted
from indexer.providers.mask import PYTHON, installed
from indexer.storage import store
from indexer.storage.local import Local
from indexer.worker.scheduler import commit, event, fenced

MAX_BYTES = 24 * 1024**2


def validate(data, request, duration):
    frames = data["frames"]
    if not 1 <= len(frames) <= 120 or data["reason"] not in ("limit", "end", "cut", "gap", "lost"):
        raise ValueError("No reliable selection")
    n, d = data["tb"]
    a = request["at_ms"]
    if min(n, d) <= 0:
        raise ValueError("Invalid clock")
    anchor = frames[-1 if request["reverse"] else 0]
    if not anchor["at"] <= a < anchor["end"]:
        raise ValueError("Unobserved anchor")
    if frames[-1]["end"] - frames[0]["at"] > 5000:
        raise ValueError("Window overflow")
    previous = -1
    for row in frames:
        pts = int(row["pts"])
        ms = row["at"]
        if not (
            pts > previous
            and round(pts * n * 1000 / d) == ms
            and 0 <= ms < row["end"] <= duration
            and row["end"] - ms <= 250
            and abs(ms - a) <= request["duration_ms"]
        ):
            raise ValueError("Invalid mask time")
        previous = pts
        validate_box(row["box"])
        png = base64.b64decode(row["png"], validate=True)
        with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
            if max(image.size) > 720 or image.mode != "RGBA":
                raise ValueError("Invalid overlay")
            image.verify()
    return frames


async def analyze(job):
    backend = store()
    if not installed() or not isinstance(backend, Local):
        raise ValueError("Local masks unavailable")

    async def check(topic=None):
        async with engine.begin() as db:
            if not await db.scalar(select(t.jobs.c.id).where(fenced(job))):
                raise Conflict
            if not await permitted(db, job, job.revision_id, "mask"):
                raise ValueError("Missing mask review")
            if topic:
                await event(db, job, topic, job.id)

    await check("job.analyzing")
    async with engine.begin() as db:
        row = (
            await db.execute(
                select(t.renditions, t.revisions.c.duration_ms)
                .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
                .where(within(t.renditions, job), t.renditions.c.revision_id == job.revision_id)
            )
        ).one()
        prompt = (
            await db.execute(
                select(t.mask_prompts).where(
                    within(t.mask_prompts, job), t.mask_prompts.c.track_id == job.id
                )
            )
        ).one()
    if backend.stat(row.object_ref) != (row.size, row.version):
        raise ValueError("Changed rendition")
    request = prompt.points
    proc = await asyncio.create_subprocess_exec(
        str(PYTHON.resolve()),
        "-m",
        "tools.local_mask",
        str(backend.path(row.object_ref)),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=MAX_BYTES,
    )

    async def receive():
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(request).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        while True:
            line = await proc.stdout.readline()
            if not line.startswith(b"frames "):
                await proc.wait()
                return line
            _, current, total = line.split()
            if not 1 <= int(current) <= int(total) <= 120:
                raise ValueError("Invalid progress")
            async with engine.begin() as db:
                if not await db.scalar(select(t.jobs.c.id).where(fenced(job)).with_for_update()):
                    raise Conflict
                await db.execute(
                    t.tracks.update()
                    .where(within(t.tracks, job), t.tracks.c.id == job.id)
                    .values(state=f"{int(current)}/{int(total)}")
                )

    task = asyncio.create_task(receive())
    try:
        async with asyncio.timeout(1200):
            while not task.done():
                if not (await asyncio.wait([task], timeout=2))[0]:
                    await check()
            raw = task.result()
            if proc.returncode or not 0 < len(raw) <= MAX_BYTES:
                raise ValueError("Mask prediction failed")
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    data = json.loads(raw)
    frames = validate(data, request, row.duration_ms)
    await check("job.publishing")
    key = backend.promote(backend.put_staged(io.BytesIO(raw)))

    async def publish(db, job, rows):
        if not await permitted(db, job, job.revision_id, "mask") or backend.stat(
            row.object_ref
        ) != (row.size, row.version):
            raise Conflict
        n, d = data["tb"]
        first, last = rows[0], rows[-1]
        span = dict(
            **scope(job),
            start_ms=first["at"],
            end_ms=last["end"],
            start_pts=int(first["pts"]),
            end_pts=max(int(last["pts"]) + 1, round(last["end"] * d / (1000 * n))),
            continuity_id=f"rendition-{n}/{d}",
        )
        await db.execute(
            t.mask_prompts.update()
            .where(t.mask_prompts.c.id == prompt.id)
            .values(anchor_pts=int(rows[-1 if request["reverse"] else 0]["pts"]))
        )
        await db.execute(
            t.tracks.update().where(t.tracks.c.id == job.id).values(state=data["reason"])
        )
        await db.execute(
            t.fragments.insert().values(**span, track_id=job.id, method="sam2.1-tiny", confidence=0)
        )
        await db.execute(
            t.mask_chunks.insert().values(
                **span,
                prompt_id=prompt.id,
                codec="png-alpha/" + hashlib.sha256(raw).hexdigest(),
                object_ref=key,
                complete=False,
            )
        )

    try:
        await commit(job, frames, publish)
    except BaseException:
        backend.delete_derivative(key)
        raise
