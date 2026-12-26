from uuid import uuid4

import pytest
from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.session import engine
from indexer.domain.errors import Conflict
from indexer.worker.scheduler import claim, commit, enqueue
from tools.seed import identity, seed


async def test_claim_ignores_jobs_from_a_different_policy_epoch():
    await seed()
    scope = {"library_id": identity("Studio"), "tenant_id": identity("tenantStudio")}
    async with engine.begin() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        job = await enqueue(db, scope, epoch - 1, "fixture", uuid4().hex)
    assert await claim("worker", job) is None


async def test_job_controls_close_only_the_running_attempt():
    from indexer.api.routes.jobs import Action, action
    from indexer.worker.scheduler import heartbeat

    await seed()
    scope = {"library_id": identity("Studio"), "tenant_id": identity("tenantStudio")}
    async with engine.begin() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        job = await enqueue(db, scope, epoch, "fixture", uuid4().hex)
    user = dict(scope, epoch=epoch)
    first = await claim("worker", job)
    async with engine.begin() as db:
        paused = await action(
            job, Action(action="pause", expected_revision=first.revision), user, db
        )
        await action(job, Action(action="resume", expected_revision=paused["revision"]), user, db)
    second = await claim("worker", job)
    async with engine.begin() as db:
        await action(job, Action(action="cancel", expected_revision=second.revision), user, db)
    for attempt in (first, second):
        with pytest.raises(Conflict):
            await heartbeat(attempt)
    async with engine.connect() as db:
        outcomes = await db.scalars(
            select(t.attempts.c.outcome)
            .where(t.attempts.c.job_id == job)
            .order_by(t.attempts.c.token)
        )
        assert list(outcomes) == ["paused", "cancelled"]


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
    from indexer.telemetry import record

    assert record(job_id=second.id, attempt_id=second.attempt_id) == {
        "job_id": str(job),
        "attempt_id": str(second.attempt_id),
    }
    assert first.attempt_id != second.attempt_id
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


async def test_publication_allows_heartbeat_and_still_checks_expiry():
    import asyncio

    from indexer.worker.scheduler import heartbeat

    await seed()
    scope = {"library_id": identity("Studio"), "tenant_id": identity("tenantStudio")}
    async with engine.begin() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        job_id = await enqueue(db, scope, epoch, "fixture", uuid4().hex)
    first = await claim("one", job_id)

    async def renew(db, job, rows):
        await asyncio.wait_for(heartbeat(job), timeout=3)
        assert await claim("two", job_id) is None

    async def lose_lease(db, job, rows):
        await renew(db, job, rows)
        async with engine.begin() as other:
            await other.execute(
                t.jobs.update().where(t.jobs.c.id == job_id).values(expiry=func.now())
            )
        assert await claim("two", job_id) is None

    with pytest.raises(Conflict):
        await commit(first, ["late"], lose_lease)
    second = await claim("two", job_id)
    assert second.token > first.token
    await commit(second, ["winner"], renew)
    async with engine.connect() as db:
        assert list(
            await db.scalars(
                select(t.receipts.c.row_count).where(t.receipts.c.work_key == first.work_key)
            )
        ) == [1]


@pytest.mark.parametrize("retired", [True, False])
async def test_deleted_analysis_never_reports_a_late_failure(retired, monkeypatch, caplog):
    from types import SimpleNamespace

    from indexer.worker import __main__ as worker

    async def removed(job, *, database):
        raise FileNotFoundError

    async def claim_failure(job, transient):
        assert transient
        if retired:
            raise Conflict

    monkeypatch.setattr(worker, "dispatch", removed)
    monkeypatch.setattr(worker, "failure", claim_failure)
    with caplog.at_level("INFO", logger="indexer.events"):
        await worker.execute(SimpleNamespace(id=uuid4(), stage="object"))
    assert ("lease.invalidated" in caplog.text) == retired
    assert ("failed" in caplog.text) != retired


def test_meter_never_reports_guessed_counts_and_resets_per_phase(tmp_path):
    from indexer.worker.progress import Meter

    path = tmp_path / "counter"
    meter = Meter(path)
    assert meter.read("face", 1000) is None
    path.write_text("200 2")
    assert meter.read("face", 1000) == {
        "unit": "samples",
        "count": 2,
        "position": 200,
        "total": 1000,
    }
    assert meter.read("face", 1000) is None
    path.write_text("1100 9")
    assert meter.read("face", 1000) is None
    meter.value = ("frames", 1, 200, 1000)
    assert meter.read("subtitle", 1000)["unit"] == "frames"


def test_parallel_slots_exclude_all_gpu_stages():
    from indexer.policy.tracks import METHODS
    from indexer.worker.scheduler import CPU_STAGES

    assert set(CPU_STAGES) == set(METHODS)
    assert set(CPU_STAGES).isdisjoint({"frames", "transcribe", "embeddings", "mask", "reindex"})
