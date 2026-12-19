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
