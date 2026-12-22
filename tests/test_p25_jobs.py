"""Recording-sized pages preserve scope and stage identities."""

from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes.jobs import job_info, jobs
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.worker.scheduler import enqueue
from tools.seed import identity, seed


async def test_reconnect_resets_a_lost_cursor_and_rechecks_role(monkeypatch):
    from contextlib import asynccontextmanager
    from datetime import timedelta
    from types import SimpleNamespace

    from sqlalchemy import func

    from indexer.api.routes import jobs as routes

    await seed()
    tenant, library, sid = uuid4(), uuid4(), uuid4()
    async with engine.connect() as db:
        # Keep this subscription on the same uncommitted synthetic library.
        @asynccontextmanager
        async def begin():
            yield db

        async def connected():
            return False

        monkeypatch.setattr(routes, "engine", SimpleNamespace(begin=begin))
        await db.execute(t.tenants.insert().values(id=tenant))
        await db.execute(t.libraries.insert().values(id=library, tenant_id=tenant, title="Test"))
        await db.execute(
            t.sessions.insert().values(
                id=sid,
                principal_id=identity("reviewer"),
                csrf="fixture",
                expires_at=func.now() + timedelta(minutes=5),
            )
        )
        await db.execute(
            t.memberships.insert().values(
                tenant_id=tenant,
                library_id=library,
                principal_id=identity("reviewer"),
                role="reviewer",
                state="active",
            )
        )
        request = SimpleNamespace(
            cookies={"indexer": str(sid)},
            method="GET",
            client=SimpleNamespace(host="127.0.0.1"),
            headers={"Last-Event-ID": str(uuid4())},
            is_disconnected=connected,
        )
        feed = (await routes.events(request, library)).body_iterator
        try:
            reset = await anext(feed)
            assert "event: snapshot.required" in reset and "id:\n" in reset
            assert await anext(feed) == ": heartbeat\n\n"
        finally:
            await feed.aclose()

        request.headers.clear()
        feed = (await routes.events(request, library)).body_iterator
        await db.execute(
            t.memberships.update()
            .where(t.memberships.c.library_id == library)
            .values(role="viewer")
        )
        assert "event: policy.changed" in await anext(feed)
        with pytest.raises(StopAsyncIteration):
            await anext(feed)


async def test_recording_pages_and_stage_details(monkeypatch):
    await seed()
    monkeypatch.setattr(settings, "auth_mode", "local")
    actor = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    epoch = 100_000 + uuid4().int % 1_000_000
    owner = dict(actor, epoch=epoch, role="reviewer")
    expected = {}
    async with engine.connect() as db:
        for _ in range(2):
            video, revision = uuid4(), uuid4()
            await db.execute(
                t.sources.insert().values(
                    **actor, id=video, title="Same.mp4", kind="video", state="published"
                )
            )
            await db.execute(
                t.revisions.insert().values(
                    **actor,
                    id=revision,
                    video_id=video,
                    version=1,
                    object_ref=str(revision),
                    object_version="1",
                    size=1,
                    content_digest="0" * 64,
                    duration_ms=4000,
                )
            )
            core = await enqueue(db, actor, epoch, "subtitle", "test", revision)
            await db.execute(t.jobs.update().where(t.jobs.c.id == core).values(state="committed"))
            children = {
                await enqueue(db, actor, epoch, kind, "analysis/" + str(core), revision)
                for kind in ("face", "voice", "object")
            }
            await enqueue(db, actor, epoch - 1, "scene", "expired", revision)
            expected[video] = {core, *children}
            parent = await job_info(core, owner, db)
            assert {row["id"] for row in parent["analyses"]} == children
            assert parent["other_stages"] == []
            stage = await job_info(next(iter(children)), owner, db)
            assert {row["id"] for row in stage["other_stages"]} == expected[video] - {stage["id"]}

        for chosen, members in expected.items():
            scoped = await jobs(owner, db, by_video=True, limit=1, video_id=chosen)
            assert {item["id"] for item in scoped["items"]} == members
            assert scoped["next_cursor"] is None
            assert not (await jobs(owner, db, video_id=chosen, by_video=True, offset=1))["items"]

        for offset in range(2):
            page = await jobs(owner, db, by_video=True, limit=1, offset=offset)
            assert page["next_cursor"] == (1 if offset == 0 else None)
            video = page["items"][0]["video_id"]
            assert {item["id"] for item in page["items"]} == expected.pop(video)
        assert not expected

        # A caller without recording visibility must not learn which jobs share a source.
        operator = dict(owner, role="operator")
        with pytest.raises(HTTPException) as denied:
            await jobs(operator, db, video_id=video, by_video=True)
        assert denied.value.status_code == 403
        hidden = await jobs(operator, db, by_video=True, limit=1)
        assert len(hidden["items"]) == 1
        assert hidden["items"][0]["video_id"] is None
        assert "other_stages" not in await job_info(core, operator, db)
        other = dict(owner, library_id=identity("Workshop"), tenant_id=identity("tenantWorkshop"))
        assert not (await jobs(other, db, by_video=True))["items"]
        assert not (await jobs(other, db, by_video=True, video_id=video))["items"]
        with pytest.raises(HTTPException) as exc:
            await job_info(core, other, db)
        assert exc.value.status_code == 404
        await db.rollback()
