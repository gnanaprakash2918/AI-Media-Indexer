import hashlib
import json
import logging
import random
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import and_, func, literal, or_, select
from sqlalchemy.dialects.postgresql import insert

from indexer.db import tables as t
from indexer.db.scope import scope, within
from indexer.db.session import engine
from indexer.domain.errors import Conflict
from indexer.policy.decide import decide
from indexer.telemetry import emit

j = t.jobs.c
lease = timedelta(seconds=60)
CPU_STAGES = ("object", "face", "voice", "sound", "ocr", "scene")


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()


async def enqueue(db, user, epoch, stage, version, revision=None):
    key = digest([scope(user), revision, epoch, stage, version, "fixture-v1"])
    statement = (
        insert(t.jobs)
        .values(
            **scope(user),
            epoch=epoch,
            stage=stage,
            revision_id=revision,
            work_key=key,
            input_version=version,
            state="ready",
        )
        .on_conflict_do_nothing()
        .returning(j.id)
    )
    created = await db.scalar(statement)
    job_id = created or await db.scalar(select(j.id).where(within(t.jobs, user), j.work_key == key))
    emit(
        "job.queued" if created else "job.duplicate",
        job_id=job_id,
        stage=stage,
    )
    return job_id


async def lock_library(db, user):
    return await db.scalar(
        select(t.libraries.c.epoch).where(t.libraries.c.id == user["library_id"]).with_for_update()
    )


async def event(db, user, topic, resource, *, measurement=None):
    await lock_library(db, user)
    seq = await db.scalar(
        select(func.coalesce(func.max(t.outbox.c.seq), 0) + 1).where(within(t.outbox, user))
    )
    await db.execute(
        t.outbox.insert().values(
            **scope(user),
            seq=seq,
            topic=topic,
            created_at=func.clock_timestamp(),
            payload={
                "resource": str(resource),
                "epoch": str(user["epoch"]),
                **({"measurement": measurement} if measurement else {}),
            },
        )
    )

    if topic.startswith("job."):
        emit(
            topic,
            logging.DEBUG if topic == "job.progress" else logging.INFO,
            job_id=resource,
            **(measurement or {}),
        )
    elif topic == "generation.published":
        emit(topic, generation_id=resource)
    else:
        emit(topic)


async def claim(owner, job_id=None, *, cpu=None, database=None):
    if database is None:
        database = engine
    async with database.begin() as db:
        due = or_(
            and_(j.state.in_(["ready", "retry_wait"]), j.ready_at <= func.now()),
            and_(j.state == "running", j.expiry <= func.now()),
        )
        current_policy = (
            select(t.libraries.c.id)
            .where(
                t.libraries.c.id == j.library_id,
                t.libraries.c.tenant_id == j.tenant_id,
                t.libraries.c.epoch == j.epoch,
            )
            .exists()
        )
        stmt = select(t.jobs).where(due, current_policy)
        if job_id:
            stmt = stmt.where(j.id == job_id)
        else:
            stmt = stmt.where(j.stage != "fixture")
            if cpu is not None:
                stmt = stmt.where(j.stage.in_(CPU_STAGES) if cpu else j.stage.not_in(CPU_STAGES))
        candidate = (
            (
                await db.execute(
                    stmt.order_by(j.priority.desc(), j.ready_at, j.id)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
            )
            .mappings()
            .first()
        )
        if not candidate:
            return None
        if candidate.state == "running":
            await db.execute(
                t.attempts.update()
                .where(t.attempts.c.job_id == candidate.id, t.attempts.c.token == candidate.token)
                .values(outcome="expired")
            )
        attempt_id = uuid4()
        row = (
            (
                await db.execute(
                    t.jobs.update()
                    .where(j.id == candidate.id)
                    .values(
                        state="running",
                        token=j.token + 1,
                        owner=owner,
                        revision=j.revision + 1,
                        expiry=func.now() + lease,
                    )
                    .returning(t.jobs, literal(attempt_id).label("attempt_id"))
                )
            )
            .mappings()
            .one()
        )
        started_at = await db.scalar(
            t.attempts.insert()
            .values(**scope(row), id=attempt_id, job_id=row.id, token=row.token, outcome="running")
            .returning(t.attempts.c.started_at)
        )
    reclaimed = candidate.state == "running"
    emit(
        "job.reclaimed" if reclaimed else "job.claimed",
        logging.WARNING if reclaimed else logging.INFO,
        job_id=row.id,
        attempt_id=attempt_id,
        stage=row.stage,
        attempt=row.token,
        lane="cpu" if row.stage in CPU_STAGES else "primary",
        queue_ms=max(0, (started_at - candidate.ready_at).total_seconds() * 1000)
        if not reclaimed
        else None,
    )
    return row


def fenced(job):
    return and_(
        j.id == job.id,
        j.owner == job.owner,
        j.token == job.token,
        j.expiry > func.clock_timestamp(),
        j.state == "running",
    )


async def heartbeat(job):
    async with engine.begin() as db:
        if not await db.scalar(
            t.jobs.update()
            .where(fenced(job))
            .values(expiry=func.clock_timestamp() + lease)
            .returning(j.id)
        ):
            raise Conflict


async def commit(job, rows, publish=None):
    async with engine.begin() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == job.library_id).with_for_update()
        )
        # FOR KEY SHARE excludes competing FOR UPDATE claims but lets a heartbeat
        # update expiry during a large publication. The library lock serializes
        # policy and job controls. finish() rechecks the entire fence on write.
        if epoch != job.epoch or not await db.scalar(
            select(j.id).where(fenced(job)).with_for_update(read=True, key_share=True)
        ):
            raise Conflict
        if job.revision_id and not await decide(db, job, job.revision_id, "process", None, epoch):
            raise Conflict
        if publish:
            await publish(db, job, rows)
        await db.execute(
            t.receipts.insert().values(
                **scope(job), work_key=job.work_key, output_digest=digest(rows), row_count=len(rows)
            )
        )
        await finish(db, job, "committed")
    emit("job.receipt", job_id=job.id, rows=len(rows))


async def close_attempts(db, user, state, job_id=None):
    """Record interrupted attempts without rewriting outcomes from previous leases."""
    a = t.attempts.c
    statement = (
        t.attempts.update()
        .where(
            within(t.jobs, user),
            a.job_id == j.id,
            a.token == j.token,
            a.outcome == "running",
            j.state == state,
        )
        .values(outcome=state)
    )
    if job_id is not None:
        statement = statement.where(j.id == job_id)
    await db.execute(statement)


async def finish(db, job, state, delay=0):
    updated = await db.scalar(
        t.jobs.update()
        .where(fenced(job))
        .values(
            state=state,
            owner=None,
            expiry=None,
            revision=j.revision + 1,
            # now() is fixed at transaction start, before the publication writes.
            ready_at=func.clock_timestamp() + timedelta(seconds=delay),
        )
        .returning(j.id)
    )
    if not updated:
        raise Conflict
    await db.execute(
        t.attempts.update()
        .where(t.attempts.c.job_id == job.id, t.attempts.c.token == job.token)
        .values(outcome=state)
    )
    await event(db, job, "job.progress", job.id)


async def failure(job, transient):
    retry = transient and job.token < 5
    delay = random.uniform(0, min(60, 2 ** min(job.token, 6))) if retry else 0
    async with engine.begin() as db:
        # Keep the same library -> job lock order as publication and cancellation.
        if await lock_library(db, job) != job.epoch:
            raise Conflict
        await finish(db, job, "retry_wait" if retry else "failed", delay)
    return delay if retry else None
