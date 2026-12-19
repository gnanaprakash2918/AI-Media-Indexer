from uuid import uuid4

import pytest
from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.session import engine
from indexer.domain.errors import Conflict
from indexer.worker.scheduler import claim, commit, enqueue
from tools.seed import identity, seed


async def test_fence():
    await seed()
    scope = {"library_id": identity("Studio"), "tenant_id": identity("tenantStudio")}
    async with engine.begin() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        key = uuid4().hex
        job = await enqueue(db, scope, epoch, "fixture", key)
        assert job == await enqueue(db, scope, epoch, "fixture", key)
    first = await claim("one", job)
    assert await claim("two", job) is None
    async with engine.begin() as db:
        await db.execute(t.jobs.update().where(t.jobs.c.id == job).values(expiry=func.now()))
    second = await claim("two", job)
    async with engine.connect() as db:
        assert (
            await db.scalar(
                select(t.attempts.c.outcome).where(
                    t.attempts.c.job_id == job, t.attempts.c.token == first.token
                )
            )
            == "expired"
        )
    assert second.token > first.token
    with pytest.raises(Conflict):
        await commit(first, [])
    await commit(second, [])
    with pytest.raises(Conflict):
        await commit(second, [])
    async with engine.connect() as db:
        assert (
            await db.scalar(
                select(func.count())
                .select_from(t.receipts)
                .where(t.receipts.c.work_key == second.work_key)
            )
            == 1
        )
