import pytest

from tools.restore import reconcile


def test_closed():
    with pytest.raises(ValueError):
        reconcile({"a": 3}, {"a": 2})
    assert reconcile({"a": 2}, {"a": 5, "b": 1}) == {"a": 5, "b": 1}
    with pytest.raises(ValueError):
        reconcile({"a": 1}, {})


async def test_withdrawal_fences_reads_and_jobs():
    from datetime import UTC, datetime, timedelta
    from uuid import uuid4

    from sqlalchemy import select

    from indexer.api.routes.privacy import withdraw
    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.policy.decide import decide
    from indexer.worker.scheduler import enqueue

    async with engine.connect() as db, db.begin() as tx:
        tid, lib, actor, participant, source, revision = [uuid4() for _ in range(6)]
        scope = {"tenant_id": tid, "library_id": lib}
        principal = {**scope, "principal_id": actor, "epoch": 0}
        await db.execute(t.tenants.insert().values(id=tid))
        await db.execute(t.libraries.insert().values(id=lib, tenant_id=tid, title="isolation"))
        await db.execute(t.principals.insert().values(id=actor, subject_ref=str(actor)))
        await db.execute(
            t.participants.insert().values(**scope, id=participant, private_ref="synthetic")
        )
        await db.execute(
            t.bindings.insert().values(
                **scope,
                participant_id=participant,
                principal_id=actor,
                state="verified",
                expires_at=datetime.now(UTC) + timedelta(minutes=5),
            )
        )
        await db.execute(
            t.sources.insert().values(
                **scope, id=source, title="test", state="published", kind="file"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **scope,
                id=revision,
                video_id=source,
                version=1,
                object_ref="test",
                object_version="1",
                size=1,
                content_digest="fixture",
                duration_ms=10,
            )
        )
        await db.execute(
            t.reviews.insert().values(
                **scope,
                revision_id=revision,
                reviewer=actor,
                purpose="playback",
                decision="nonpersonal",
                modality="all",
                start_ms=0,
                end_ms=10,
                epoch=0,
            )
        )
        job = await enqueue(db, scope, 0, "fixture", "test", revision)
        assert await decide(db, principal, revision, "playback", None, 0)
        receipt = await withdraw("unique", principal, db)
        assert await withdraw("unique", principal, db) == receipt
        assert not await decide(db, principal, revision, "playback", None, 0)
        assert not await decide(db, principal, revision, "playback", None, 1)
        assert await db.scalar(select(t.jobs.c.state).where(t.jobs.c.id == job)) == "cancelled"
        await tx.rollback()
