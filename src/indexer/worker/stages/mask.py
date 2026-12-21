"""Publish a leased, cancellable mask track in bounded chunks. Preview only."""

import asyncio
import base64
import hashlib
import io
import json
import logging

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
from indexer.telemetry import emit
from indexer.worker.scheduler import commit, event, fenced, lock_library

MAX_BYTES = 24 * 1024**2


def continuous(previous, incoming, reverse):
    a, b = (incoming, previous) if reverse else (previous, incoming)
    return int(a["pts"]) < int(b["pts"]) and a["end"] <= b["at"] <= a["at"] + 250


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
            if topic:
                # Acquire the publication lock before a shared review lock.
                await lock_library(db, job)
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
    emit("provider.start", provider="mask")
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

    chunks: list[dict] = []
    reverse = request["reverse"]
    edge = None
    count = 0
    anchor_pts = 0

    async def receive():
        nonlocal edge, count, anchor_pts
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(request).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        while True:
            # One bounded model output at a time. Never buffer the whole movie.
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=1200)
            if not line or len(line) > MAX_BYTES:
                raise ValueError("Mask prediction failed")
            if line.startswith(b"frames "):
                _, current, total = line.split()
                if not 1 <= int(current) <= int(total) <= 120:
                    raise ValueError("Invalid progress")
                async with engine.begin() as db:
                    if not await db.scalar(
                        select(t.jobs.c.id).where(fenced(job)).with_for_update()
                    ):
                        raise Conflict
                    await db.execute(
                        t.tracks.update()
                        .where(within(t.tracks, job), t.tracks.c.id == job.id)
                        .values(state=f"{count + int(current)}/{count + int(total)}")
                    )
                emit(
                    "mask.progress",
                    logging.DEBUG,
                    frames=count + int(current),
                    total=count + int(total),
                )
                continue
            data = json.loads(line)
            if "done" in data:
                if not chunks or data["done"] not in ("end", "lost", "cut", "gap", "limit"):
                    raise ValueError("No reliable selection")
                if code := await asyncio.wait_for(proc.wait(), timeout=60):
                    emit("provider.failed", logging.ERROR, provider="mask", exit_code=abs(code))
                    raise ValueError("Mask prediction failed")
                return data["done"]
            if edge is not None:
                if not request.get("follow") or data["tb"] != edge["tb"]:
                    raise ValueError("Unexpected continuation")
                incoming = data["frames"][-1 if reverse else 0]
                if not continuous(edge, incoming, reverse):
                    raise ValueError("Mask sequence interrupted")
                approval = dict(request, at_ms=incoming["at"])
            else:
                approval = request
            frames = validate(data, approval, row.duration_ms)
            if not count:
                anchor_pts = int(frames[-1 if reverse else 0]["pts"])
            count += len(frames)
            edge = dict(frames[0 if reverse else -1], tb=data["tb"])
            first, last = frames[0], frames[-1]
            n, d = data["tb"]
            await check()
            key = backend.promote(backend.put_staged(io.BytesIO(line)))
            chunks.append(
                dict(
                    **scope(job),
                    start_ms=first["at"],
                    end_ms=last["end"],
                    start_pts=int(first["pts"]),
                    end_pts=max(int(last["pts"]) + 1, round(last["end"] * d / (1000 * n))),
                    continuity_id=f"rendition-{n}/{d}",
                    prompt_id=prompt.id,
                    codec="png-alpha/" + hashlib.sha256(line).hexdigest(),
                    object_ref=key,
                    complete=False,
                )
            )

    async def publish(db, job, rows):
        if not await permitted(db, job, job.revision_id, "mask") or backend.stat(
            row.object_ref
        ) != (row.size, row.version):
            raise Conflict
        first, last = (rows[-1], rows[0]) if reverse else (rows[0], rows[-1])
        await db.execute(
            t.mask_prompts.update()
            .where(t.mask_prompts.c.id == prompt.id)
            .values(anchor_pts=anchor_pts)
        )
        await db.execute(t.tracks.update().where(t.tracks.c.id == job.id).values(state=reason))
        await db.execute(
            t.fragments.insert().values(
                **scope(job),
                start_ms=first["start_ms"],
                end_ms=last["end_ms"],
                start_pts=first["start_pts"],
                end_pts=last["end_pts"],
                continuity_id=first["continuity_id"],
                track_id=job.id,
                method="sam2.1-tiny",
                confidence=0,
            )
        )
        for offset in range(0, len(rows), 500):
            await db.execute(t.mask_chunks.insert(), rows[offset : offset + 500])

    task = asyncio.create_task(receive())
    committed = False
    try:
        while not task.done():
            if not (await asyncio.wait([task], timeout=2))[0]:
                await check()
        reason = task.result()
        await check("job.publishing")
        await commit(job, chunks, publish)
        committed = True
        emit(
            "mask.complete",
            logging.WARNING if reason in ("lost", "gap", "cut") else logging.INFO,
            frames=count,
            batches=len(chunks),
            outcome=reason,
        )
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if not committed:
            for chunk in chunks:
                backend.delete_derivative(chunk["object_ref"])
