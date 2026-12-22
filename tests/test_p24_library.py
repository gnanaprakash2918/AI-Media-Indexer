"""Recover only current, owner-visible work on the selected revisions."""

from datetime import timedelta
from uuid import uuid4

from sqlalchemy import func

from indexer.api.routes import jobs, recordings
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.worker.scheduler import enqueue
from tools.seed import identity, seed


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
