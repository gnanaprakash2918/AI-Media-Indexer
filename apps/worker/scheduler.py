from __future__ import annotations

import argparse
import asyncio
import logging
import socket
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.worker.stages.s0_proxy import run_s0_proxy
from apps.worker.stages.s1_core_index import run_s1_core_index
from apps.worker.stages.s2_enrich import run_s2_enrich
from apps.worker.stages.s3_hierarchy import run_s3_hierarchy
from packages.core.config import Settings, get_settings
from packages.core.db import (
    StageRun,
    claim_next_stage_run,
    complete_stage_run,
    create_engine,
    create_session_factory,
    fail_stage_run,
    heartbeat_stage_run,
    reap_expired_leases,
    session_scope,
)
from packages.core.storage import LocalObjectStore, ObjectStore

logger = logging.getLogger(__name__)

StageFn = Callable[[AsyncSession, ObjectStore, Settings, StageRun], Awaitable[dict[str, Any]]]


@dataclass(slots=True)
class WorkerScheduler:
    """Durable PostgreSQL SKIP LOCKED stage scheduler with lease heartbeats and reaper."""

    session_factory: async_sessionmaker[AsyncSession]
    object_store: ObjectStore
    settings: Settings
    handlers: dict[str, StageFn]
    worker_id: str = ""
    lease_seconds: int = 120

    def __post_init__(self) -> None:
        if not self.worker_id:
            self.worker_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"

    async def run_once(self) -> bool:
        """Claim and execute at most one pending stage run. Returns True if work ran."""
        async with session_scope(self.session_factory) as session:
            await reap_expired_leases(session)
            run = await claim_next_stage_run(
                session,
                worker_id=self.worker_id,
                stages=list(self.handlers.keys()),
                lease_seconds=self.lease_seconds,
            )
        if run is None:
            return False

        handler = self.handlers.get(run.stage)
        if handler is None:
            async with session_scope(self.session_factory) as session:
                await fail_stage_run(
                    session,
                    run_id=run.id,
                    worker_id=self.worker_id,
                    error_message=f"No handler registered for stage {run.stage}",
                )
            return True

        stop_hb = asyncio.Event()
        hb_task = asyncio.create_task(self._heartbeat_loop(run.id, stop_hb))
        try:
            async with session_scope(self.session_factory) as session:
                result = await handler(session, self.object_store, self.settings, run)
                await complete_stage_run(
                    session,
                    run_id=run.id,
                    worker_id=self.worker_id,
                    result_json=result,
                    outbox_event_type=f"{run.stage}.completed",
                )
        except Exception as exc:
            logger.exception("Stage %s failed for run %s", run.stage, run.id)
            async with session_scope(self.session_factory) as session:
                await fail_stage_run(
                    session,
                    run_id=run.id,
                    worker_id=self.worker_id,
                    error_message=str(exc),
                )
        finally:
            stop_hb.set()
            await hb_task
        return True

    async def _heartbeat_loop(self, run_id: uuid.UUID, stop_event: asyncio.Event) -> None:
        interval = max(5.0, self.lease_seconds / 3.0)
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except TimeoutError:
                async with session_scope(self.session_factory) as session:
                    await heartbeat_stage_run(
                        session,
                        run_id=run_id,
                        worker_id=self.worker_id,
                        lease_seconds=self.lease_seconds,
                    )

    async def run_forever(self, *, poll_interval_s: float = 1.0, stop_event: asyncio.Event | None = None) -> None:
        stop = stop_event or asyncio.Event()
        while not stop.is_set():
            did_work = await self.run_once()
            if not did_work:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=poll_interval_s)
                except TimeoutError:
                    pass


def default_handlers() -> dict[str, StageFn]:
    return {
        "s0_proxy": run_s0_proxy,
        "s1_core_index": run_s1_core_index,
        "s2_enrich": run_s2_enrich,
        "s3_hierarchy": run_s3_hierarchy,
    }


async def _run_cli(once: bool, poll_interval: float) -> None:
    settings = get_settings()
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    store = LocalObjectStore(settings.object_store_path)
    scheduler = WorkerScheduler(
        session_factory=factory,
        object_store=store,
        settings=settings,
        handlers=default_handlers(),
    )
    try:
        if once:
            await scheduler.run_once()
        else:
            await scheduler.run_forever(poll_interval_s=poll_interval)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Media-Indexer durable worker")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(_run_cli(args.once, args.poll_interval))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
