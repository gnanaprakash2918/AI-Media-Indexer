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
