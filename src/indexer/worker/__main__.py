import asyncio
import logging
import os
import time
from contextlib import suppress
from uuid import uuid4

from indexer.db.session import service_engine, settings
from indexer.domain.errors import Conflict
from indexer.policy.tracks import METHODS
from indexer.storage import withdrawal
from indexer.storage.purge import sweep
from indexer.telemetry import configured, elapsed, emit, scope

from .progress import monitor
from .scheduler import claim, commit, failure, heartbeat


async def renew(job):
    while True:
        await asyncio.sleep(15)
        await heartbeat(job)
        emit("lease.renewed", logging.DEBUG)


async def dispatch(job, *, database=None):
    if job.stage == "mask":
        from .stages.mask import analyze as mask

        await mask(job)
        return
    if job.stage in METHODS:
        from .stages.tracks import analyze

        await analyze(job)
        return
    if job.stage in ("subtitle", "transcribe", "playback", "reindex", "frames", "embeddings"):
        from .stages.index import index

        await index(job, database=database)
        return
    if job.stage == "fixture":
        await commit(job, [job.input_version])
        return
    raise ValueError("Unsupported stage")


async def execute(job, *, database=None):
    start = time.perf_counter()
    with scope(
        job_id=job.id,
        stage=job.stage,
        attempt_id=getattr(job, "attempt_id", None),
        attempt=getattr(job, "token", None),
    ) as counters:
        emit("job.started")
        pulse = asyncio.create_task(renew(job))
        try:
            async with monitor(job):
                await dispatch(job, database=database)
            emit("job.committed", elapsed_ms=elapsed(start), **counters.summary())
        except Conflict:
            emit("lease.invalidated", logging.WARNING, elapsed_ms=elapsed(start))
        except asyncio.CancelledError:
            emit("job.cancelled", logging.WARNING, elapsed_ms=elapsed(start))
            raise
        except Exception as exc:  # noqa: BLE001 - sanitize errors at the service boundary
            try:
                delay = await failure(job, not isinstance(exc, ValueError))
            except Conflict:
                emit("lease.invalidated", logging.WARNING, elapsed_ms=elapsed(start))
            else:
                retry = delay is not None
                emit(
                    "job.retry" if retry else "job.failed",
                    logging.WARNING if retry else logging.ERROR,
                    error=exc,
                    delay_ms=delay * 1000 if retry else None,
                    elapsed_ms=elapsed(start),
                    **counters.summary(),
                )
        finally:
            pulse.cancel()
            with suppress(asyncio.CancelledError, Conflict):
                await pulse


async def run_lane(cpu, database):
    owner = uuid4().hex
    last_cleanup = 0.0
    while True:
        now = asyncio.get_running_loop().time()
        if not cpu and now - last_cleanup > 30:
            await sweep()
            async with database.begin() as db:
                await withdrawal.drain(db)
            last_cleanup = now
        if job := await claim(owner, cpu=cpu, database=database):
            await execute(job, database=database)
        else:
            await asyncio.sleep(0.6)


async def serve():
    # The primary lane owns the shared caption and frame encoder. Independent
    # analyses can use CUDA in their own subprocesses and publish through the same fence.
    workers = min(3, max(1, int(os.getenv("INDEXER_CPU_WORKERS", "2"))))
    emit(
        "service.ready", workers=workers, profile=settings.profile, backend=settings.object_backend
    )
    # Each lane polls or checks an active batch, never both at once.
    # Renewals and final publication still use independent connections.
    database = service_engine(pool_size=workers + 1)
    try:
        async with asyncio.TaskGroup() as pool:
            pool.create_task(run_lane(False, database))
            for _ in range(workers):
                pool.create_task(run_lane(True, database))
    finally:
        await database.dispose()


async def main():
    with configured("worker", settings):
        try:
            await serve()
        except Exception as exc:  # noqa: BLE001 - sanitize errors at the service boundary
            emit("service.failed", logging.CRITICAL, error=exc)
            # Keep raw driver errors and child process arguments off the terminal.
            raise SystemExit(1) from None
        finally:
            emit("service.stopping")


if __name__ == "__main__":
    asyncio.run(main())
