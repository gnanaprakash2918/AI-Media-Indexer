"""Recover only current, owner-visible work on the selected revisions."""

import json
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import event, func

from indexer.api.routes import jobs, recordings, search
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.worker.scheduler import enqueue
from tools.seed import identity, seed


async def test_catalog_previews_batch_permissions_and_require_current_video_playback():
    await seed()
    scope = {"tenant_id": uuid4(), "library_id": uuid4()}
    viewer = dict(scope, role="viewer", epoch=0)
    generation = uuid4()
    size = 1000
    videos, revisions, assets = ([uuid4() for _ in range(size)] for _ in range(3))
    async with engine.connect() as db:
        await db.execute(t.tenants.insert().values(id=scope["tenant_id"]))
        await db.execute(
            t.libraries.insert().values(
                tenant_id=scope["tenant_id"], id=scope["library_id"], title="Test"
            )
        )
        await db.execute(
            t.generations.insert().values(**scope, id=generation, state="active", model_set="test")
        )
        await db.execute(
            t.libraries.update()
            .where(t.libraries.c.id == scope["library_id"])
            .values(active_generation_id=generation)
        )
        await db.execute(
            t.sources.insert(),
            [
                dict(**scope, id=video, title="Synthetic", kind="video", state="published")
                for video in videos
            ],
        )
        await db.execute(
            t.revisions.insert(),
            [
                dict(
                    **scope,
                    id=rev,
                    video_id=videos[i],
                    version=1,
                    object_ref=str(rev),
                    object_version="1",
                    size=1,
                    content_digest="0" * 64,
                    duration_ms=4000,
                )
                for i, rev in enumerate(revisions)
            ],
        )
        await db.execute(
            t.renditions.insert(),
            [
                dict(
                    **scope,
                    id=asset,
                    revision_id=revisions[i],
                    version="1",
                    object_ref=str(asset),
                    size=1,
                    mime="audio/mp4" if i == 1 else "video/mp4",
                )
                for i, asset in enumerate(assets)
            ],
        )

        def review(i, purpose, **changes):
            return (
                dict(
                    **scope,
                    revision_id=revisions[i],
                    start_ms=0,
                    end_ms=4000,
                    modality="all",
                    decision="nonpersonal",
                    reviewer=identity("reviewer"),
                    purpose=purpose,
                    epoch=0,
                )
                | changes
            )

        await db.execute(
            t.reviews.insert(),
            [
                *(review(i, "search") for i in range(size - 1)),
                *(review(i, "playback") for i in range(1, size)),
                review(2, "playback", end_ms=1000),
                review(3, "playback", decision="unavailable"),
            ],
        )
        queries = []
        event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
        full = await search.videos(viewer, db)
        items = full["items"]
        assert {item["id"]: item["preview_asset_id"] for item in items} == {
            videos[i]: assets[i] if i >= 4 else None for i in range(size - 1)
        }
        assert [row["id"] for row in items] == sorted(videos[:-1], reverse=True)
        # Snapshot and source stream, then two permissions and two counts per batch.
        assert len(queries) <= 10
        full_queries = len(queries)
        queries.clear()
        names = await search.videos(viewer, db, view="names")
        assert names == {
            **full,
            "items": [{"id": row["id"], "title": row["title"]} for row in items],
        }
        # No poster permissions, evidence counts or management queries for names.
        assert len(queries) <= 4
        names_queries = len(queries)
        queries.clear()
        summary = await search.videos(viewer, db, view="summary")
        fields = ("id", "title", "duration_ms", "preview_asset_id", "frame_count", "cue_count")
        assert summary == {
            **full,
            "items": [{key: row[key] for key in fields} for row in items],
        }
        assert len(queries) <= full_queries

        def size_bytes(result):
            return len(json.dumps(result, separators=(",", ":"), default=str).encode())

        sizes = [size_bytes(result) for result in (full, summary, names)]
        print(
            "Catalog bytes and SQL calls (full, summary, names)",
            sizes,
            [full_queries, len(queries), names_queries],
        )
        assert sizes[2] * 2 < sizes[0] and sizes[1] < sizes[0]


async def test_resume_list_filters_scope_live_workers_and_replaced_failures(monkeypatch):
    await seed()
    monkeypatch.setattr(settings, "auth_mode", "local")
    owner = {
        "tenant_id": identity("tenantStudio"),
        "library_id": identity("Studio"),
        "role": "reviewer",
        "epoch": 17,
    }
    scope = {k: owner[k] for k in ("tenant_id", "library_id")}
    video, rev = uuid4(), uuid4()
    async with engine.connect() as db:
        await db.execute(
            t.sources.insert().values(
                **scope, id=video, title="Synthetic", kind="video", state="published"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **scope,
                id=rev,
                video_id=video,
                version=1,
                object_ref=str(rev),
                object_version="1",
                size=1,
                content_digest="0" * 64,
                duration_ms=4000,
            )
        )

        async def stage(kind, state, seconds=0, epoch=17):
            job = await enqueue(db, owner, epoch, kind, str(uuid4()), rev)
            await db.execute(
                t.jobs.update()
                .where(t.jobs.c.id == job)
                .values(
                    state=state,
                    created_at=func.now() + timedelta(seconds=seconds),
                    expiry=func.now() + timedelta(seconds=seconds) if state == "running" else None,
                )
            )
            return job

        paused = await stage("face", "paused")
        failed = await stage("voice", "failed")
        lost = await stage("object", "running", -10)
        await stage("ocr", "running", 10)
        await stage("sound", "paused", epoch=16)
        await stage("embeddings", "failed", -5)
        await stage("embeddings", "committed")
        result = await jobs.resumable_jobs(db, owner, [rev])
        assert {item["id"]: item["state"] for item in result[rev]} == {
            paused: "paused",
            failed: "failed",
            lost: "interrupted",
        }
        assert not await jobs.resumable_jobs(db, owner, [uuid4()])
        assert not await jobs.resumable_jobs(db, dict(owner, role="viewer"), [rev])
        assert not await jobs.resumable_jobs(
            db, dict(owner, library_id=identity("Workshop")), [rev]
        )

        # An unfinished upload can own multiple attempts. Show it once, and
        # resume each affected stage using the exact revision the owner saw.
        owner["principal_id"] = identity("reviewer")
        await db.execute(t.sources.update().where(t.sources.c.id == video).values(state="reviewed"))
        await db.execute(
            t.uploads.insert().values(
                **scope,
                principal_id=owner["principal_id"],
                name_display="Synthetic",
                size=1,
                part_size=1,
                kind="media",
                language="und",
                state="complete",
                revision_id=rev,
                expires_at=func.now() + timedelta(hours=1),
            )
        )

        async def pending(user):
            rows = (await recordings.pending(user, db))["items"]
            return [row for row in rows if row["id"] == video]

        assert not await pending(dict(owner, principal_id=uuid4()))
        [row] = await pending(owner)
        assert row["resumable"] == result[rev]
        for item in row["resumable"]:
            action = "retry" if item["state"] == "failed" else "resume"
            response = await jobs.action(
                item["id"],
                jobs.Action(action=action, expected_revision=item["revision"]),
                owner,
                db,
            )
            assert response["state"] == "ready" and response["id"] == item["id"]
        [updated] = await pending(owner)
        assert updated["resumable"] == []


async def test_rebuild_never_substitutes_analysis_or_another_operation(monkeypatch):
    import pytest
    from fastapi import HTTPException
    from sqlalchemy import select

    from indexer.providers.local import speech_codec

    await seed()
    monkeypatch.setattr(settings, "auth_mode", "local")
    monkeypatch.setattr(settings, "object_backend", "local")
    monkeypatch.setattr(recordings, "enabled", lambda *args: True)
    monkeypatch.setattr(recordings, "speech_enabled", lambda: True)
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    video, rev = uuid4(), uuid4()
    async with engine.connect() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        owner = dict(scope, epoch=epoch, role="reviewer")
        await db.execute(
            t.sources.insert().values(
                **scope, id=video, title="Rebuild", kind="video", state="published"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **scope,
                id=rev,
                video_id=video,
                version=1,
                object_ref=str(rev),
                object_version="1",
                size=1,
                content_digest="0" * 64,
                duration_ms=4000,
            )
        )
        await db.execute(
            t.reviews.insert().values(
                **scope,
                revision_id=rev,
                start_ms=0,
                end_ms=4000,
                modality="all",
                decision="nonpersonal",
                reviewer=identity("reviewer"),
                purpose="process",
                epoch=epoch,
            )
        )
        await db.execute(
            t.streams.insert().values(
                **scope,
                revision_id=rev,
                kind="subtitle",
                codec=speech_codec(),
                tb_num=1,
                tb_den=1000,
                details={},
            )
        )

        async def request(**options):
            return (
                await recordings.reindex(video, recordings.Reindex(**options), uuid4(), owner, db)
            )["job_id"]

        other = [
            await enqueue(db, owner, epoch, kind, str(uuid4()), rev) for kind in ("scene", "mask")
        ]
        other.append(await enqueue(db, owner, epoch - 1, "frames", "und:old", rev))
        frames = await request(frames_only=True)
        assert frames not in other and await request(frames_only=True) == frames
        for options in [{"embeddings_only": True}, {"language": "en"}]:
            with pytest.raises(HTTPException) as conflict:
                await request(**options)
            assert conflict.value.status_code == 409
        await db.execute(t.jobs.update().where(t.jobs.c.id == frames).values(state="committed"))
        speech = await request(language="en")
        assert speech != frames and speech == await request(language="en")
        with pytest.raises(HTTPException) as conflict:
            await request(language="ta")
        assert conflict.value.status_code == 409
