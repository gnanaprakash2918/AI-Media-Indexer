from __future__ import annotations

import asyncio
import socket
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from apps.api.main import create_app
from packages.core.config import Settings
from packages.core.db.models import ChunkState, Library, Shot, Video, ms_range
from packages.core.db.repos import (
    ChunkSpec,
    bulk_upsert,
    claim_batch,
    enqueue_chunks,
    mark_done,
    mark_failed,
    query_overlapping,
    requeue_running,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import LocalObjectStore


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)


@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Live Postgres not reachable on localhost:5432")
@pytest.mark.asyncio
async def test_postgres_chunk_repo_and_timeline_repo_live() -> None:
    engine = create_engine()
    factory = create_session_factory(engine)
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()

    try:
        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"test-lib-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    content_hash=f"hash-{vid_id}",
                    duration_ms=120_000,
                )
            )
            await session.flush()

            inserted = await enqueue_chunks(
                session,
                vid_id,
                [
                    ChunkSpec(chunk_idx=0, stage="s1a_visual", priority=1, start_ms=0, end_ms=60_000),
                    ChunkSpec(chunk_idx=1, stage="s1a_visual", priority=10, start_ms=55_000, end_ms=120_000),
                    ChunkSpec(chunk_idx=2, stage="s1a_visual", priority=5, start_ms=0, end_ms=10_000),
                ],
            )
            assert len(inserted) == 3

            # Idempotent re-enqueue should insert 0 new rows
            dup = await enqueue_chunks(
                session,
                vid_id,
                [ChunkSpec(chunk_idx=0, stage="s1a_visual", priority=99)],
            )
            assert dup == []

        # Concurrent SKIP LOCKED claims across two transactions
        async with factory() as s1, factory() as s2:
            batch1 = await claim_batch(s1, "s1a_visual", limit=1, worker_id="w1")
            batch2 = await claim_batch(s2, "s1a_visual", limit=1, worker_id="w2")
            assert len(batch1) == 1
            assert len(batch2) == 1
            assert batch1[0].chunk_idx == 1  # highest priority (10)
            assert batch2[0].chunk_idx == 2  # skipped locked row, claimed priority 5
            await s1.commit()
            await s2.commit()

        async with session_scope(factory) as session:
            done_row = await mark_done(session, batch1[0].id)
            assert done_row is not None and done_row.status == "done"

            failed_retry = await mark_failed(session, batch2[0].id, "transient error")
            assert failed_retry is not None
            assert failed_retry.status == "pending"
            assert failed_retry.retries == 1

            # Claim chunk 0 and simulate crash -> requeue_running resets only running, not done
            running_batch = await claim_batch(session, "s1a_visual", limit=1, worker_id="w3")
            assert len(running_batch) == 1
            reset_count = await requeue_running(session, worker_id="w3")
            assert reset_count == 1
            still_done = await session.get(ChunkState, batch1[0].id)
            assert still_done is not None and still_done.status == "done"

        # Timeline bulk_upsert + && range overlap query
        shot_a = uuid.uuid4()
        shot_b = uuid.uuid4()
        async with session_scope(factory) as session:
            upserted = await bulk_upsert(
                session,
                Shot,
                [
                    {"id": shot_a, "video_id": vid_id, "span": ms_range(0, 10_000), "shot_idx": 0},
                    {"id": shot_b, "video_id": vid_id, "span": ms_range(20_000, 30_000), "shot_idx": 1},
                ],
            )
            assert len(upserted) == 2

            # Upsert update on conflict
            updated = await bulk_upsert(
                session,
                Shot,
                [{"id": shot_a, "video_id": vid_id, "span": ms_range(0, 12_000), "shot_idx": 0, "transition_type": "cut"}],
            )
            assert updated[0].transition_type == "cut"

            hits = await query_overlapping(session, Shot, vid_id, 11_000, 21_000)
            assert [h.id for h in hits] == [shot_a, shot_b]
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()


@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Live Postgres not reachable on localhost:5432")
@pytest.mark.asyncio
async def test_fastapi_ingest_live_db(tmp_path: Path) -> None:
    engine = create_engine()
    factory = create_session_factory(engine)
    lib_id = uuid.uuid4()
    store = LocalObjectStore(tmp_path / "live_store")

    try:
        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"api-lib-{lib_id}"))

        application = create_app(Settings())
        application.state.engine = engine
        application.state.session_factory = factory
        application.state.object_store = store

        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as client:
            resp = await client.post(
                f"/libraries/{lib_id}/videos",
                files={"file": ("demo.mp4", b"live-demo-bytes", "video/mp4")},
            )
            assert resp.status_code == 202
            payload = resp.json()
            vid_id = uuid.UUID(payload["video_id"])
            assert payload["job_status"] == "pending"

            status_resp = await client.get(f"/libraries/{lib_id}/videos/{vid_id}")
            assert status_resp.status_code == 200
            assert status_resp.json()["status"] == "queued"

        async with session_scope(factory) as session:
            chunk = await session.scalar(
                select(ChunkState).where(
                    ChunkState.video_id == vid_id, ChunkState.stage == "s0_proxy"
                )
            )
            assert chunk is not None and chunk.status == "pending"
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()
        await asyncio.sleep(0)
