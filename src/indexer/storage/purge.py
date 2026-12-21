"""Private, retryable deletion of local media objects after the catalogue commit."""

import asyncio
import logging

from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.storage.local import Local
from indexer.telemetry import emit

TOPIC = "private.local_purge"


async def schedule(db, scope, keys):
    # The caller holds the library lock, serializing its event sequence.
    seq = await db.scalar(
        select(func.coalesce(func.max(t.outbox.c.seq), 0) + 1).where(
            t.outbox.c.library_id == scope["library_id"]
        )
    )
    emit("purge.scheduled", count=len(keys))
    return await db.scalar(
        t.outbox.insert()
        .values(**scope, seq=seq, topic=TOPIC, payload={"keys": sorted(keys)})
        .returning(t.outbox.c.id)
    )


def remove(keys):
    backend = Local(settings.media_root)
    for key in keys:
        path = backend.path(key)
        if not path.resolve().is_relative_to(settings.media_root.resolve()):
            raise ValueError("Object outside local storage")
        path.unlink(missing_ok=True)


async def sweep(task=None):
    if settings.object_backend != "local" or settings.profile != "fixture":
        return
    async with engine.begin() as db:
        query = select(t.outbox).where(t.outbox.c.topic == TOPIC).with_for_update(skip_locked=True)
        if task:
            query = query.where(t.outbox.c.id == task)
        for row in (await db.execute(query.limit(10))).all():
            try:
                await asyncio.to_thread(remove, row.payload["keys"])
            except OSError as exc:
                emit("purge.retry", logging.WARNING, error=exc)
                continue  # A file may still be open on Windows. The worker retries it.
            await db.execute(t.outbox.delete().where(t.outbox.c.id == row.id))
            emit("purge.complete", count=len(row.payload["keys"]))
