from __future__ import annotations

import os
import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from apps.api.main import create_app
from packages.core.config import Settings
from packages.core.db import (
    MediaAsset,
    StageRun,
    Video,
    claim_next_stage_run,
    complete_stage_run,
    create_engine,
    create_session_factory,
    enqueue_stage_run,
    reap_expired_leases,
    session_scope,
)
from packages.core.storage import LocalObjectStore


class _DummySession:
    def __init__(self, obj: object = None) -> None:
        self._obj = obj

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def scalar(self, *args, **kwargs):
        return self._obj

    async def execute(self, *args, **kwargs):
        return AsyncMock()

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None


async def test_health_and_range_streaming_api(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path / "objects")
    video_id = uuid.uuid4()
    key = f"videos/{video_id}/proxy.mp4"
    payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    await store.put_bytes(key, payload)

    fake_asset = MediaAsset(
        video_id=video_id,
        asset_type="proxy",
        object_key=key,
        mime_type="video/mp4",
        byte_size=len(payload),
    )

    def _fake_factory():
        return _DummySession(fake_asset)

    app = create_app(
        settings=Settings(object_store_path=tmp_path / "objects"),
        session_factory=_fake_factory,  # type: ignore[arg-type]
        object_store=store,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_full = await client.get(f"/media/{video_id}/stream")
        assert r_full.status_code == 200
        assert r_full.content == payload

        r_range = await client.get(f"/media/{video_id}/stream", headers={"Range": "bytes=10-19"})
        assert r_range.status_code == 206
        assert r_range.headers["Content-Range"] == f"bytes 10-19/{len(payload)}"
        assert r_range.content == payload[10:20]


@pytest.mark.asyncio
async def test_postgres_skip_locked_and_worker_kill_reaper() -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with running Postgres to execute DB integration tests")

    dsn = os.getenv(
        "POSTGRES_DSN",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_media",
    )
    engine = create_engine(dsn)
    factory = create_session_factory(engine)
    vid = uuid.uuid4()
    try:
        async with session_scope(factory) as session:
            session.add(
                Video(
                    id=vid,
                    title="queue-test",
                    content_hash=f"hash-{vid}",
                )
            )
            await session.flush()
            run = await enqueue_stage_run(session, video_id=vid, stage="s0_proxy")
            run_id = run.id

        async with session_scope(factory) as session:
            claimed = await claim_next_stage_run(
                session, worker_id="dead-worker", stages=["s0_proxy"], lease_seconds=0
            )
            assert claimed is not None and claimed.id == run_id

        # Simulate worker death -> lease expired -> reaper recovers job
        async with session_scope(factory) as session:
            reaped = await reap_expired_leases(session)
            assert reaped >= 1

        async with session_scope(factory) as session:
            reclaimed = await claim_next_stage_run(
                session, worker_id="live-worker", stages=["s0_proxy"], lease_seconds=60
            )
            assert reclaimed is not None and reclaimed.attempt == 2
            ok = await complete_stage_run(
                session,
                run_id=reclaimed.id,
                worker_id="live-worker",
                result_json={"ok": True},
                outbox_event_type="s0_proxy.completed",
            )
            assert ok is True
    finally:
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(StageRun).where(StageRun.video_id == vid))
            await session.execute(delete(Video).where(Video.id == vid))
        await engine.dispose()
