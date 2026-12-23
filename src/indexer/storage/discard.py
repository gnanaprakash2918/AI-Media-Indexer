"""Collect discarded uploads and unpublished objects after transaction commit."""

import asyncio
import logging

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import func, select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.storage import store
from indexer.storage.base import validate
from indexer.storage.local import Local
from indexer.telemetry import emit


async def queue(db, actor, keys, *, attempt_id=None):
    return await db.scalar(
        t.disposals.insert()
        .values(
            **scope(actor),
            backend=settings.object_backend,
            object_keys=sorted(set(keys)),
            attempt_id=attempt_id,
        )
        .returning(t.disposals.c.id)
    )


def remove(keys):
    backend = store()
    for key in keys:
        validate(key)
        if isinstance(backend, Local):
            path = backend.path(key)
            if not path.resolve().is_relative_to(backend.root.resolve()):
                raise ValueError("Object outside local storage")
            path.unlink(missing_ok=True)
        else:
            backend.client.delete_object(Bucket=backend.bucket, Key=key)


async def drain(task=None, *, failed_attempt=None):
    d = t.disposals.c
    a, j = t.attempts.c, t.jobs.c
    live = (
        select(a.id)
        .join(t.jobs, a.job_id == j.id)
        .where(
            a.id == d.attempt_id,
            a.token == j.token,
            j.state == "running",
            j.expiry > func.clock_timestamp(),
        )
        .exists()
    )
    eligible = d.attempt_id.is_(None) | ~live
    if failed_attempt is not None:
        # A failed caller may release only its own reservation, even while
        # it still holds the job lease. Publication removes this row atomically.
        eligible = (d.id == task) & (d.attempt_id == failed_attempt)
    async with engine.begin() as db:
        query = (
            select(t.disposals)
            .where(d.backend == settings.object_backend, eligible)
            .order_by(d.created_at)
            .limit(10)
            .with_for_update(skip_locked=True)
        )
        if task:
            query = query.where(d.id == task)
        for row in await db.execute(query):
            try:
                await asyncio.to_thread(remove, row.object_keys)
            except (OSError, BotoCoreError, ClientError, ValueError) as exc:
                emit("purge.retry", logging.WARNING, error=exc)
                continue
            await db.execute(t.disposals.delete().where(d.id == row.id))


async def discard_transfer(db, row, *, completed=False):
    """The parent upload is locked. Never touch a registered revision's source."""
    u, p = t.uploads.c, t.parts.c
    targets = (u.id == row.id) | (u.binding == row.id)
    unattached = u.revision_id.is_(None)
    if completed:
        targets = u.binding == row.id
    children = (
        await db.execute(
            t.uploads.update()
            .where(within(t.uploads, row), targets, unattached, u.principal_id == row.principal_id)
            .values(state="cancelled")
            .returning(u.id, u.object_ref, u.kind)
        )
    ).all()
    ids = {child.id for child in children}
    keys = []
    if ids:
        await db.execute(t.uploads.update().where(u.id.in_(ids)).values(object_ref=None))
    if not completed:
        ids.add(row.id)
    # Completion keeps the ordered digests through the retry window. Its
    # original staged bytes can go immediately. Expiry retires the metadata.
    if ids:
        keys.extend(
            await db.scalars(
                t.parts.delete()
                .where(within(t.parts, row), p.upload_id.in_(ids))
                .returning(p.object_ref)
            )
        )
    if completed:
        keys.extend(
            await db.scalars(
                select(p.object_ref).where(within(t.parts, row), p.upload_id == row.id)
            )
        )
    keys = [validate(key, "stage") for key in keys]
    for child in children:
        if child.object_ref and child.kind == "subtitle":
            keys.append(validate(child.object_ref, "source"))
    return await queue(db, row, keys) if keys else None


async def expire(upload_id=None):
    u, p = t.uploads.c, t.parts.c
    parts = select(p.id).where(p.upload_id == u.id).exists()
    pending = (u.revision_id.is_(None) & (u.state != "cancelled")) | parts
    query = (
        select(t.uploads)
        .where(pending, (u.expires_at <= func.now()) | (u.state == "cancelled"))
        .order_by(u.expires_at, u.id)
        .limit(20)
        .with_for_update(skip_locked=True)
    )
    if upload_id:
        query = query.where(u.id == upload_id)
    async with engine.begin() as db:
        rows = (await db.execute(query)).mappings()
        return [task for row in rows if (task := await discard_transfer(db, row))]
