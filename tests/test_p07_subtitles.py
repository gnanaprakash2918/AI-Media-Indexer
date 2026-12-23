import pytest

from indexer.media.subtitles import parse


def test_cue():
    cue = list(parse("1\n100:00:04,000 --> 100:00:05,300\nமீரா Blue Lantern\n\n"))
    assert cue == [(360004000, 360005300, "மீரா Blue Lantern")]
    with pytest.raises(ValueError):
        list(parse("1\n01:00:05,000 --> 01:00:04,000\nReversed"))


def test_track_selection_only_for_explicit_local_review(monkeypatch):
    from fastapi import HTTPException
    from pydantic import ValidationError

    from indexer.api.routes import uploads
    from indexer.policy import tracks

    monkeypatch.setattr(tracks, "installed", lambda kind: kind != "face")
    args = {"expected_revision": 0, "decision": "reviewed_local_nonpersonal"}
    assert uploads.Review(**args).analyses == ()
    assert uploads.approved_analyses(
        uploads.Review(**args, analyses=["ocr", "scene"]), {"video"}
    ) == ("ocr", "scene")
    for choices in (["voice"], ["face"], ["scene", "scene"]):
        with pytest.raises(HTTPException):
            uploads.approved_analyses(uploads.Review(**args, analyses=choices), {"video"})
    with pytest.raises(HTTPException):
        uploads.approved_analyses(
            uploads.Review(
                expected_revision=0, decision="reviewed_synthetic_nonpersonal", analyses=["scene"]
            ),
            {"video"},
        )
    with pytest.raises(ValidationError):
        uploads.Review(**args, analyses=["mask"])


def test_review_all_installed_analyses_adapts_to_actual_streams(monkeypatch):
    from fastapi import HTTPException

    from indexer.api.routes import uploads
    from indexer.policy import tracks

    config = {
        "expected_revision": 0,
        "decision": "reviewed_local_nonpersonal",
        "adapt_to_streams": True,
    }
    review = uploads.Review(**config, analyses=list(tracks.METHODS))
    monkeypatch.setattr(tracks, "installed", lambda _: True)
    assert set(uploads.approved_analyses(review, {"video"})) == {"scene", "face", "object", "ocr"}
    assert set(uploads.approved_analyses(review, {"audio"})) == {"sound", "voice"}
    assert set(uploads.approved_analyses(review, {"audio", "video"})) == set(tracks.METHODS)
    assert uploads.approved_analyses(uploads.Review(**config), {"video"}) == ()
    monkeypatch.setattr(tracks, "installed", lambda k: k != "object")
    with pytest.raises(HTTPException) as error:
        uploads.approved_analyses(review, {"video"})
    assert error.value.status_code == 503


async def test_long_cue_batch_preserves_every_reference_in_order():
    from uuid import uuid4

    from indexer.db import tables as t
    from indexer.worker.stages.index import save_cues

    class Capture:
        def __init__(self):
            self.tables = {table: [] for table in (t.observations, t.segments, t.links)}
            self.calls = 0

        async def execute(self, statement, items):
            self.calls += 1
            assert 1 <= len(items) <= 512
            self.tables[statement.table].extend(items)

    job = {"tenant_id": uuid4(), "library_id": uuid4(), "revision_id": uuid4()}
    cues = [(i * 1000, i * 1000 + 700, "வணக்கம் " + str(i)) for i in range(2049)]
    capture = Capture()
    ids = await save_cues(capture, job, cues, uuid4(), uuid4(), "srt-1", "ta", True)
    assert capture.calls == 15 and len(set(ids)) == len(cues)
    for cue, observation, segment, link, identity in zip(
        cues,
        capture.tables[t.observations],
        capture.tables[t.segments],
        capture.tables[t.links],
        ids,
        strict=True,
    ):
        assert link["observation_id"] == observation["id"] == identity
        assert link["segment_id"] == segment["id"]
        assert (segment["start_ms"], segment["end_ms"], observation["text"]) == cue
        assert observation["language"] == "ta" and observation["provenance"] == "sidecar"
        assert segment["revision_id"] == job["revision_id"]
    empty = Capture()
    assert await save_cues(empty, job, [], uuid4(), uuid4(), "asr", "en", False) == []
    assert empty.calls == 0


def test_preview_ownership_follows_publication(transfer, monkeypatch, tmp_path):
    import asyncio
    from pathlib import Path
    from uuid import UUID

    from sqlalchemy import func, select

    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.storage import discard
    from indexer.storage.base import new_key
    from indexer.storage.local import Local
    from indexer.worker import scheduler
    from indexer.worker.stages import index as stage

    client, root, send = transfer
    _, _, finish = send(Path(".local/fixtures/lantern.mp4").read_bytes())
    url = root + "/videos/" + finish()["video_id"]
    result = (
        client.post(
            url + "/review",
            json={"expected_revision": 0, "decision": "reviewed_local_nonpersonal"},
            headers={"Idempotency-Key": "preview"},
        )
        .raise_for_status()
        .json()
    )

    async def fail(*args):
        raise RuntimeError("injected failure")

    promote = Local.promote

    def fail_after_write(*args, **kwargs):
        promote(*args, **kwargs)
        raise RuntimeError("injected failure")

    async def exercise():
        job = await scheduler.claim("first", UUID(result["job_id"]))
        for module, name, failure in [
            (Local, "promote", fail_after_write),
            (stage, "encode_features", fail),
            (scheduler, "finish", fail),
        ]:
            with monkeypatch.context() as patch:
                patch.setattr(module, name, failure)
                with pytest.raises(RuntimeError, match="injected failure"):
                    await stage.index(job)
            assert not list((tmp_path / "derived").glob("*"))
            assert not list((tmp_path / "stage").glob("*"))

        # A crashed worker cannot run its own cleanup. A sweep must skip an
        # active owner, then collect the abandoned copy after lease loss.
        orphan = new_key("derived")
        (tmp_path / orphan).write_bytes(b"abandoned")
        async with engine.begin() as db:
            task = await discard.queue(db, job, [orphan], attempt_id=job.attempt_id)
        await discard.drain(task)
        assert (tmp_path / orphan).exists()
        async with engine.begin() as db:
            await db.execute(t.jobs.update().where(t.jobs.c.id == job.id).values(expiry=func.now()))
        retry = await scheduler.claim("next", job.id)
        await discard.drain(task)
        assert not (tmp_path / orphan).exists()
        await stage.index(retry)
        async with engine.begin() as db:
            assert not await db.scalar(
                select(t.disposals.c.id).where(
                    t.disposals.c.attempt_id.in_([job.attempt_id, retry.attempt_id])
                )
            )
            key = (
                await db.execute(
                    select(t.renditions.c.object_ref).where(
                        t.renditions.c.revision_id == retry.revision_id
                    )
                )
            ).scalar_one()
            assert (
                await db.execute(
                    select(t.receipts.c.id).where(t.receipts.c.work_key == job.work_key)
                )
            ).scalar_one()
        assert list((tmp_path / "derived").glob("*")) == [tmp_path / key]

    asyncio.run(exercise())
    client.delete(url).raise_for_status()
    assert not list((tmp_path / "derived").glob("*"))
