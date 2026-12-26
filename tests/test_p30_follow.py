"""Whole-video face playback is recording-local, group-based and read-only."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes import timeline
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.worker.scheduler import enqueue
from indexer.worker.stages import tracks
from tools.seed import identity, seed


@pytest.mark.asyncio
async def test_follow_face_returns_only_current_permitted_group_across_cuts(monkeypatch):
    await seed()
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    user = dict(scope, principal_id=uuid4(), epoch=1)
    video, rev = uuid4(), uuid4()
    approved = True

    async def source(db, actor, video_id):
        assert actor == user and video_id == video
        return SimpleNamespace(id=rev, duration_ms=90000)

    async def permitted(db, actor, revision, purpose):
        assert actor["library_id"] == user["library_id"] and revision == rev and purpose == "face"
        return approved

    monkeypatch.setattr(timeline, "recording_source", source)
    monkeypatch.setattr(timeline, "permitted", permitted)
    monkeypatch.setattr(tracks, "permitted", permitted)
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
                duration_ms=90000,
            )
        )
        job_id = await enqueue(db, scope, 1, "face", "test", rev)
        job = (
            (
                await db.execute(
                    t.jobs.update()
                    .where(t.jobs.c.id == job_id)
                    .values(state="committed")
                    .returning(t.jobs)
                )
            )
            .mappings()
            .one()
        )
        rows = []
        for i, ms in enumerate([400, 1900, 29900, 65000, 67000]):
            rows.append(
                {
                    "key": str(i),
                    "start_ms": ms,
                    "end_ms": ms + (290 if ms == 65000 else 240),
                    "uncertain": False,
                    "overlap": False,
                    "detections": [
                        dict(
                            pts=(ms + delta) * 90,
                            box={"xyxy": [0.1, 0.2, 0.3, 0.4], "tb": [1, 90000]},
                            status="observed",
                            score=0.98,
                            **{"class": "face"},
                        )
                        for delta in (0, 250 if ms == 65000 else 200)
                    ],
                }
            )
        await tracks.publish(db, job, rows, groups=[["0", "2", "3"]])
        anchor = await db.scalar(
            timeline.measurements(user, rev)
            .with_only_columns(t.detections.c.id, maintain_column_froms=True)
            .where(t.detections.c.pts == 400 * 90)
        )

        async def window(ms):
            return await timeline.follow_face(video, anchor, ms, user, db)

        first = await window(0)
        assert first["appearances"] == 3
        assert first["previous_ms"] is None and first["next_ms"] == 65000
        assert [s["at"] for s in first["samples"]] == [400, 600, 29900]
        assert first["samples"][1]["end"] == 640
        # Carry the last measurement into the next window only until it expires.
        middle = await window(30000)
        assert [(s["at"], s["end"]) for s in middle["samples"]] == [(29900, 30100), (30100, 30140)]
        assert middle["previous_ms"] == 29900 and middle["next_ms"] == 65000
        last = await window(60000)
        assert [s["at"] for s in last["samples"]] == [65000, 65250]
        assert [s["end"] for s in last["samples"]] == [65250, 65290]
        assert last["next_ms"] is None
        assert first["group_id"] == last["group_id"]
        with pytest.raises(HTTPException) as bad:
            await timeline.follow_face(video, uuid4(), 0, user, db)
        assert bad.value.status_code == 404
        approved = False
        with pytest.raises(HTTPException) as hidden:
            await window(0)
        assert hidden.value.status_code == 404
