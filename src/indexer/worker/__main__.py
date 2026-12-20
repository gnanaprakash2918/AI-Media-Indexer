import asyncio
import json
import logging
from contextlib import suppress
from uuid import uuid4

from indexer.domain.errors import Conflict
from indexer.policy.tracks import METHODS
from indexer.storage.purge import sweep
from indexer.telemetry import record

from .scheduler import claim, commit, failure, heartbeat

logger = logging.getLogger(__name__)


async def renew(job):
    while True:
        await asyncio.sleep(15)
        await heartbeat(job)


async def dispatch(job):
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

        await index(job)
        return
    if job.stage == "fixture":
        await commit(job, [job.input_version])
        return
    raise ValueError("Unsupported stage")


async def execute(job):
    pulse = asyncio.create_task(renew(job))
    try:
        await dispatch(job)
        logger.info(json.dumps(record(job_id=job.id, stage=job.stage, outcome="success")))
    except Conflict:
        logger.info("Lease invalidated")
    except Exception as exc:  # noqa: BLE001 - isolate each job at the worker boundary
        try:
            await failure(job, not isinstance(exc, ValueError))
        except Conflict:
            logger.info("Lease invalidated")
        else:
            logger.error(json.dumps(record(job_id=job.id, stage=job.stage, outcome="failed")))
    finally:
        pulse.cancel()
        with suppress(asyncio.CancelledError, Conflict):
            await pulse


async def main():
    print("Worker ready", flush=True)
    owner = uuid4().hex
    last_cleanup = 0.0
    while True:
        now = asyncio.get_running_loop().time()
        if now - last_cleanup > 30:
            await sweep()
            last_cleanup = now
        if job := await claim(owner):
            await execute(job)
        else:
            await asyncio.sleep(0.6)


if __name__ == "__main__":
    asyncio.run(main())
