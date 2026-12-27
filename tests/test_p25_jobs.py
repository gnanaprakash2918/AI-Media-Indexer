"""Recording-sized pages preserve scope and stage identities."""

from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes.jobs import job_info, jobs
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.worker.scheduler import enqueue
from tools.seed import identity, seed


async def test_job_breakdown_is_scoped_to_the_run_and_final_attempt(search_catalog):
    from datetime import UTC, datetime, timedelta

    db, owner, scope, _, _, revisions = search_catalog
    start = datetime(2026, 1, 1, tzinfo=UTC)

    def at(ms):
        return start + timedelta(milliseconds=ms)

    async def completed(kind, version, queued, attempts, finished):
        key = await enqueue(db, scope, 0, kind, version, revisions[0])
        await db.execute(
            t.jobs.update()
            .where(t.jobs.c.id == key)
            .values(
                state="committed", token=len(attempts), created_at=at(queued), ready_at=at(finished)
            )
        )
        for token, ms in enumerate(attempts, 1):
            await db.execute(
                t.attempts.insert().values(
                    **scope,
                    job_id=key,
                    token=token,
                    started_at=at(ms),
                    outcome="committed" if token == len(attempts) else "expired",
                )
            )
        return key

    core = await completed("transcribe", "test", 0, [200, 1500], 5600)
    face = await completed("face", f"analysis/{core}", 5600, [5700], 8100)
    await completed("embeddings", "separate rebuild", 9000, [9100], 15000)
    for seq, (job, ms, topic, epoch) in enumerate(
        [
            (core, 250, "job.frames", 0),  # lost lease
            (core, 1550, "job.preparing", 0),
            (core, 1850, "job.analyzing", 0),
            (core, 1900, "job.measured", 0),
            (core, 2700, "job.embedding", 1),
            (core, 3850, "job.frames", 0),
            (core, 5100, "job.publishing", 0),
            (core, 6100, "job.clips", 0),  # beyond this attempt
            (face, 5710, "job.analyzing", 0),
            (face, 7800, "job.clustering", 0),
            (face, 8000, "job.publishing", 0),
        ]
    ):
        await db.execute(
            t.outbox.insert().values(
                **scope,
                seq=seq,
                created_at=at(ms),
                topic=topic,
                payload={"resource": str(job), "epoch": str(epoch), "private": "hidden"},
            )
        )
    detail = await job_info(core, owner, db)
    assert detail["timing"] == {
        "queue_ms": 200,
        "previous_ms": 1300,
        "steps": [
            {"step": "setup", "duration_ms": 50},
            {"step": "job.preparing", "duration_ms": 300},
            {"step": "job.analyzing", "duration_ms": 2000},
            {"step": "job.frames", "duration_ms": 1250},
            {"step": "job.publishing", "duration_ms": 500},
        ],
    }
    (child,) = detail["analyses"]
    assert child["timing"]["steps"][2] == {"step": "job.clustering", "duration_ms": 200}
    assert "timing" not in detail["other_stages"][0]
    assert (await job_info(face, owner, db))["parent_job_id"] == core
    assert "timing" not in await job_info(core, dict(owner, role="operator"), db)
    assert all("timing" not in row for row in (await jobs(owner, db))["items"])


async def test_latest_job_events_use_scoped_resource_index_with_generic_plans(monkeypatch):
    from sqlalchemy import text

    from indexer.api.routes.jobs import listing

    monkeypatch.setattr(settings, "auth_mode", "local")
    scope = {"tenant_id": uuid4(), "library_id": uuid4()}
    statement = listing(dict(scope, epoch=0, role="reviewer"))
    compiled = statement.compile(
        dialect=engine.dialect, compile_kwargs={"render_postcompile": True}
    )
    # The indexed JSON property must remain fixed even in prepared statements.
    # The library scope stays parameterized.
    assert "resource" not in compiled.params.values()
    assert str(compiled).count("->> 'resource'") == 2
    assert scope["library_id"] in compiled.params.values()
    async with engine.connect() as db:
        # A small shared outbox can favor the sequence index. Copy the migrated
        # indexes and give the planner a selective, repeatable event history.
        await db.exec_driver_sql(
            "create temp table outbox (like public.outbox including all) on commit drop"
        )
        await db.execute(
            text("""
                insert into pg_temp.outbox (tenant_id, library_id, seq, topic, payload)
                select :tenant_id, :library_id, i, 'job.frames',
                       jsonb_build_object('resource', gen_random_uuid())
                from generate_series(1, 4096) as events(i)
            """),
            scope,
        )
        await db.exec_driver_sql("analyze pg_temp.outbox")

        # EXPLAIN EXECUTE plans the real listing. A forced generic plan ignores
        # argument values, so NULLs suffice for the statement's bind slots.
        await db.exec_driver_sql("set local plan_cache_mode = force_generic_plan")
        await db.exec_driver_sql(f"prepare job_listing as {compiled}")
        args = ", ".join("NULL" for _ in compiled.positiontup)
        result = await db.exec_driver_sql(f"explain (costs off) execute job_listing({args})")
        # LIKE assigns new index names. Both stage and measurement must use
        # the resource in the scoped index condition, before any row filtering.
        plan = list(result.scalars())
        lookups = [line for line in plan if "Index Cond:" in line and "->> 'resource'" in line]
        assert len(lookups) == 2, plan
        assert all("tenant_id" in line and "library_id" in line for line in lookups), plan


async def test_resume_after_worker_exit_requeues_only_an_expired_attempt(monkeypatch):
    from datetime import timedelta

    from sqlalchemy import func, select

    from indexer.api.routes.jobs import Action, action

    await seed()
    monkeypatch.setattr(settings, "auth_mode", "local")
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    owner = dict(scope, epoch=1, role="reviewer")
    async with engine.connect() as db:
        job = await enqueue(db, owner, 1, "embeddings", str(uuid4()))
        jobs_table = t.jobs
        revision = await db.scalar(
            jobs_table.update()
            .where(jobs_table.c.id == job)
            .values(
                state="running", token=1, owner="worker", expiry=func.now() + timedelta(minutes=2)
            )
            .returning(jobs_table.c.revision)
        )
        await db.execute(
            t.attempts.insert().values(**scope, job_id=job, token=1, outcome="running")
        )
        resume = Action(action="resume", expected_revision=revision)
        with pytest.raises(HTTPException) as denied:
            await action(job, resume, owner, db)
        assert denied.value.status_code == 409
        await db.execute(
            jobs_table.update()
            .where(jobs_table.c.id == job)
            .values(expiry=func.now() - timedelta(minutes=2))
        )
        assert (await job_info(job, owner, db))["interrupted"]
        assert (await action(job, resume, owner, db))["state"] == "ready"
        assert (
            await db.scalar(select(t.attempts.c.outcome).where(t.attempts.c.job_id == job))
            == "expired"
        )
        with pytest.raises(HTTPException) as stale:
            await action(job, resume, owner, db)
        assert stale.value.status_code == 409


async def test_reindex_silent_video_tracks_only_the_selected_clip_model(monkeypatch, tmp_path):
    from contextlib import asynccontextmanager
    from io import BytesIO
    from types import SimpleNamespace

    import numpy as np
    from sqlalchemy import select

    from indexer.api.routes import recordings, search
    from indexer.providers import clips
    from indexer.search.coverage import coverage
    from indexer.storage.local import Local
    from indexer.worker import scheduler
    from indexer.worker.stages import index

    await seed()
    monkeypatch.setattr(settings, "auth_mode", "local")
    monkeypatch.setattr(settings, "object_backend", "local")
    monkeypatch.setattr(settings, "local_retrieval", True)
    monkeypatch.setattr(settings, "clip_model", "gemma")
    for module in (recordings, search, index):
        monkeypatch.setattr(module, "enabled", lambda *args: True)
    storage = Local(tmp_path)
    key = storage.promote(storage.put_staged(BytesIO(b"synthetic")))
    size, version = storage.stat(key)
    monkeypatch.setattr(index, "store", lambda: storage)
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    video, revision, generation = uuid4(), uuid4(), uuid4()
    async with engine.connect() as db:
        # Keep the route, worker and reader on one rollback-only test transaction.
        @asynccontextmanager
        async def begin():
            yield db

        for module in (scheduler, index):
            monkeypatch.setattr(module, "engine", SimpleNamespace(begin=begin))
        await db.execute(
            t.generations.insert().values(
                **scope, id=generation, state="active", model_set="fixture"
            )
        )
        epoch = await db.scalar(
            t.libraries.update()
            .where(t.libraries.c.id == scope["library_id"])
            .values(active_generation_id=generation)
            .returning(t.libraries.c.epoch)
        )
        owner = dict(scope, epoch=epoch, role="reviewer")
        await db.execute(
            t.sources.insert().values(
                **scope, id=video, title="Silent", kind="video", state="published"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **scope,
                id=revision,
                video_id=video,
                version=1,
                object_ref=str(revision),
                object_version="1",
                size=size,
                content_digest="0" * 64,
                duration_ms=6000,
            )
        )
        await db.execute(
            t.renditions.insert().values(
                **scope,
                revision_id=revision,
                object_ref=key,
                version=version,
                size=size,
                mime="video/mp4",
            )
        )
        await db.execute(
            t.reviews.insert(),
            [
                dict(
                    **scope,
                    revision_id=revision,
                    start_ms=0,
                    end_ms=6000,
                    modality="all",
                    decision="nonpersonal",
                    reviewer=identity("reviewer"),
                    purpose=purpose,
                    epoch=epoch,
                )
                for purpose in ("search", "process")
            ],
        )
        vector = np.eye(1, 768, dtype="<f4").tobytes()
        await db.execute(
            t.frame_batches.insert().values(
                **scope,
                revision_id=revision,
                ordinal=0,
                times_ms=[0],
                space=clips.space("qwen"),
                embeddings=vector,
            )
        )

        async def dashboard(user):
            return next(
                row for row in (await search.videos(user, db))["items"] if row["id"] == video
            )

        before = await dashboard(owner)
        assert before["can_reindex"] and before["clip_count"] == before["cue_count"] == 0
        assert not (await dashboard(dict(owner, role="viewer")))["can_reindex"]
        body = recordings.Reindex(embeddings_only=True)
        queued = await recordings.reindex(video, body, uuid4(), owner, db)
        assert await recordings.reindex(video, body, uuid4(), owner, db) == queued
        job = await scheduler.claim("test", queued["job_id"])
        assert job.stage == "embeddings"

        async def frames(path, duration, progress, cuts, sink):
            sink.append(([0], vector))

        async def encode(model, path, duration, progress, sink):
            assert model == "gemma" and path == storage.path(key)
            live = await job_info(job.id, owner, db)
            assert live["step"] == "job.clips" and live["clip_count"] == 0
            sink.append(([0, 2000], vector * 2))

        monkeypatch.setattr(index.vision, "encode", frames)
        monkeypatch.setattr(clips, "encode", encode)
        await index.index(job)
        result = await job_info(job.id, owner, db)
        assert result["state"] == "committed" and result["clip_count"] == 2
        assert [item["step"] for item in result["timing"]["steps"]] == [
            "setup",
            "job.preparing",
            "job.frames",
            "job.clips",
            "job.timeline",
            "job.publishing",
        ]
        assert result["finished_at"] > result["started_at"]
        after = await dashboard(owner)
        assert after["clip_count"] == 2 and after["frame_count"] == 1
        assert (await coverage(db, owner, revision))["clip_count"] == 2
        monkeypatch.setattr(settings, "clip_model", "qwen")
        assert (await dashboard(owner))["clip_count"] == 1
        monkeypatch.setattr(settings, "clip_model", "off")
        assert (await dashboard(owner)).get("clip_count") is None
        assert (
            await db.scalar(
                select(t.renditions.c.object_ref).where(t.renditions.c.revision_id == revision)
            )
            == key
        )


async def test_reconnect_resets_a_lost_cursor_and_rechecks_role():
    from contextlib import asynccontextmanager
    from datetime import timedelta
    from types import SimpleNamespace

    from sqlalchemy import event, func
    from starlette.datastructures import MutableHeaders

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
            state=SimpleNamespace(database=SimpleNamespace(begin=begin)),
            cookies={"indexer": str(sid)},
            method="GET",
            client=SimpleNamespace(host="127.0.0.1"),
            headers=MutableHeaders({"Last-Event-ID": str(uuid4())}),
            is_disconnected=connected,
        )
        feed = (await routes.events(request, library)).body_iterator
        try:
            reset = await anext(feed)
            assert "event: snapshot.required" in reset and "id:\n" in reset
            assert await anext(feed) == ": heartbeat\n\n"
        finally:
            await feed.aclose()

        # The cursor itself stays in the result to detect expiry. An idle
        # check should not fetch the preceding 99 payloads again.
        ids = [uuid4() for _ in range(104)]
        await db.execute(
            t.outbox.insert(),
            [
                {
                    "tenant_id": tenant,
                    "library_id": library,
                    "id": key,
                    "seq": i + 1,
                    "topic": "job.measured" if i == 102 else "job.progress",
                    "payload": {"epoch": "0"},
                }
                for i, key in enumerate(ids)
            ],
        )
        reads = []

        def rows_read(conn, cursor, statement, *args):
            if "FROM outbox" in statement:
                reads.append(cursor.rowcount)

        event.listen(db.sync_connection, "after_cursor_execute", rows_read)
        for index, expected, count in [
            (103, [": heartbeat"], 1),
            (100, [str(ids[101]), str(ids[103]), ": heartbeat"], 3),
            (102, ["snapshot.required"], 100),
            (0, ["snapshot.required"], 100),
        ]:
            request.headers["Last-Event-ID"] = str(ids[index])
            feed = (await routes.events(request, library)).body_iterator
            try:
                for value in expected:
                    assert value in await anext(feed)
                assert reads.pop() == count
            finally:
                await feed.aclose()

        del request.headers["Last-Event-ID"]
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


def test_job_cleanup_requires_a_confirmed_matching_recording_and_stopped_job(transfer, tmp_path):
    from tools.make_fixture import make

    client, root, send = transfer
    source, subtitles = make(tmp_path)
    _, parent, finish = send(source.read_bytes())
    _, side, complete_side = send(subtitles.read_bytes(), parent)
    complete_side()
    video = finish(side)["video_id"]
    approved = (
        client.post(
            root + f"/videos/{video}/review",
            headers={"Idempotency-Key": uuid4().hex},
            json={"decision": "reviewed_local_nonpersonal", "expected_revision": 0},
        )
        .raise_for_status()
        .json()
    )
    url = root + "/jobs/" + approved["job_id"]
    revision = client.get(url).raise_for_status().json()["revision"]
    selection = {
        "video_id": video,
        "expected_revision": revision,
        "confirm": "remove_recording_and_history",
    }
    assert client.delete(url).status_code == 422
    assert client.delete(url, params=selection | {"video_id": str(uuid4())}).status_code == 404
    assert client.delete(url, params=selection).status_code == 409
    control = (
        client.post(url + "/actions", json={"action": "cancel", "expected_revision": revision})
        .raise_for_status()
        .json()
    )
    assert client.delete(url, params=selection).status_code == 409
    assert client.get(url).raise_for_status().json()["state"] == "cancelled"
    selection["expected_revision"] = control["revision"]
    assert client.delete(url, params=selection).status_code == 204
    assert client.get(url).status_code == 404
    assert client.delete(url, params=selection).status_code == 404
    assert client.delete(root + f"/videos/{video}").status_code == 404
