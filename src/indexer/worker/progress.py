"""Sample actual per-attempt counters without retaining frame, text or label data."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select

from indexer.db import tables as t
from indexer.db.session import engine
from indexer.policy.tracks import permitted
from indexer.telemetry import emit

from .scheduler import CPU_STAGES, event, fenced, lock_library


class Meter:
    def __init__(self, path: Path):
        self.path = path
        self.value: tuple[str, int, int, int] | None = None
        self.last: tuple[str, int] | None = None

    def read(self, stage, duration):
        if self.value is not None:
            unit, count, position, total = self.value
        else:
            try:
                position, count = map(int, self.path.read_text(encoding="ascii").split())
            except (ValueError, OSError):
                return None
            total = duration
            unit = {
                "transcribe": "cues",
                "reindex": "cues",
                "voice": "turns",
                "sound": "events",
                "ocr": "samples",
                "face": "samples",
                "object": "samples",
            }.get(stage, "items")
        if not 0 <= count <= 10**10 or not 0 <= position <= total or total <= 0:
            return None
        bucket = (unit, position * 1000 // total)
        if self.last == bucket:
            return None
        self.last = bucket
        return {"unit": unit, "count": count, "position": position, "total": total}


_active: ContextVar[Meter | None] = ContextVar("indexing_progress", default=None)


def environment():
    meter = _active.get()
    return {**os.environ, "INDEXER_PROGRESS_FILE": str(meter.path)} if meter else None


def measure(unit, count, position, total):
    meter = _active.get()
    if meter:
        meter.value = (unit, count, position, total)


async def observe(job, meter):
    duration = None
    while True:
        await asyncio.sleep(2)
        if duration is None:
            async with engine.connect() as db:
                duration = await db.scalar(
                    select(t.revisions.c.duration_ms).where(
                        t.revisions.c.id == job.revision_id,
                        t.revisions.c.library_id == job.library_id,
                        t.revisions.c.tenant_id == job.tenant_id,
                    )
                )
            if not duration:
                return
        sample = meter.read(job.stage, duration)
        if not sample:
            continue
        async with engine.begin() as db:
            if await lock_library(db, job) != job.epoch or not await db.scalar(
                select(t.jobs.c.id).where(fenced(job))
            ):
                return
            if job.stage in CPU_STAGES and not await permitted(db, job, job.revision_id, job.stage):
                return
            await event(db, job, "job.measured", job.id, measurement=sample)


@asynccontextmanager
async def monitor(job):
    if not getattr(job, "revision_id", None) or job.stage == "mask":
        yield
        return
    with TemporaryDirectory(prefix="index-meter-") as directory:
        meter = Meter(Path(directory) / "counter")
        token = _active.set(meter)
        task = asyncio.create_task(observe(job, meter))
        try:
            yield
        finally:
            task.cancel()
            (result,) = await asyncio.gather(task, return_exceptions=True)
            if isinstance(result, Exception):
                emit("meter.failed", logging.WARNING, error=result)
            _active.reset(token)
