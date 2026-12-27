import csv
import io
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi import HTTPException
from test_p22_relevance import publish_captions
from test_p22_tracks import populate

from indexer.api.routes import exports
from indexer.api.routes.exports import render, safe_field
from indexer.db import tables as t


def test_long_multilingual_transcript():
    cue = {
        "start_ms": 432000004,
        "end_ms": 432000805,
        "text": "東京 <b>\n& தமிழ்",
        "language": "und",
        "id": "a",
        "version": 4,
    }
    assert render([cue], "srt").startswith("1\n120:00:00,004 --> 120:00:00,805\n")
    assert (
        render([cue], "vtt")
        == "WEBVTT\n\n1\n120:00:00.004 --> 120:00:00.805\n東京 &lt;b&gt; &amp; தமிழ்\n\n"
    )
    assert json.loads(render([cue], "json"))["cues"] == [cue]
    assert render([cue], "txt").endswith("東京 <b> & தமிழ்\n")


def test_spreadsheet_fields():
    for unsafe in (" @SUM(1)", "=1", "+1", "-1", "\t1", "\n1"):
        assert safe_field(unsafe) == "'" + unsafe
    cue = {
        "start_ms": 1,
        "end_ms": 2,
        "language": "=1",
        "text": ' =1,"quoted"\nx',
        "id": "b",
        "version": 1,
    }
    header, row = csv.reader(io.StringIO(render([cue], "csv")))
    assert len(header) == len(row) == 6
    assert row[2:4] == ["'=1", "'" + cue["text"]]


async def reviewed_recording(search_catalog, captions):
    db, user, scope, generation, videos, revisions = search_catalog
    await populate(db, user, scope, revisions[:2])
    # The first recording has an unavailable review, the second is approved.
    # Both fixture helpers assume the first stream slot is free.
    await db.execute(
        t.streams.update().where(t.streams.c.revision_id == revisions[1]).values(ordinal=1)
    )
    await publish_captions(
        (db, user, scope, generation, videos[1:], revisions[1:]),
        captions,
        "en",
    )
    return videos[1]


async def test_insight_export_binds_whole_current_report_and_owner(search_catalog):
    db, user, _, _, _, revisions = search_catalog
    video = await reviewed_recording(search_catalog, [(200, 800, "Blue lantern")])
    request = exports.FormatChoice(format="insights")
    decision = exports.Approval(decision="reviewed_local_nonpersonal")
    original = await exports.preview(video, request, user, db)
    assert original["count"] == 3
    assert original["start_ms"] == 0 and original["end_ms"] == 4000
    with pytest.raises(HTTPException) as wrong_owner:
        await exports.download(
            video, original["id"], decision, dict(user, principal_id=uuid4()), db
        )
    assert wrong_owner.value.status_code == 404
    await db.execute(
        t.tracks.update().where(t.tracks.c.revision_id == revisions[1]).values(label="Changed")
    )
    with pytest.raises(HTTPException) as changed:
        await exports.download(video, original["id"], decision, user, db)
    assert changed.value.status_code == 409
    grant = await exports.preview(video, request, user, db)
    file = await exports.download(video, grant["id"], decision, user, db)
    assert file["filename"] == "video-insights.json"
    report = json.loads(file["content"])
    assert [row["text"] for row in report["observations"]] == ["Changed", "Blue lantern", "Changed"]
    objects = next(group for group in report["groups"] if group["kind"] == "object")
    assert objects["instances"] == [0, 2]
    assert report["sections"][0]["representative"] == 1
    with pytest.raises(HTTPException) as replay:
        await exports.download(video, grant["id"], decision, user, db)
    assert replay.value.status_code == 404
    events = await exports.audit(user, db)
    assert [event["action"] for event in events["items"]].count("insights.download") == 1
    again = await exports.preview(video, request, user, db)
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[1])
        .values(decision="unavailable")
    )
    with pytest.raises(HTTPException) as revoked:
        await exports.download(video, again["id"], decision, user, db)
    assert revoked.value.status_code == 404


async def test_insight_export_keeps_rare_evidence_and_enforces_size_and_expiry(
    search_catalog, monkeypatch
):
    db, user, *_ = search_catalog
    video = await reviewed_recording(
        search_catalog,
        [(i * 20, i * 20 + 10, f"keyword{i:03d}") for i in range(100)],
    )
    request = exports.FormatChoice(format="insights")
    decision = exports.Approval(decision="reviewed_local_nonpersonal")
    preview = await exports.preview(video, request, user, db)
    file = await exports.download(video, preview["id"], decision, user, db)
    data = json.loads(file["content"])
    assert data["snapshot"] == preview["snapshot"]
    assert data["limited_suggestions"] and len(data["observations"]) == 102
    assert data["observations"][-1]["text"] == "keyword099"
    assert len([g for g in data["groups"] if g["kind"] == "keyword"]) == 80
    expired = await exports.preview(video, request, user, db)
    await db.execute(
        t.exports.update()
        .where(t.exports.c.id == expired["id"])
        .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
    )
    with pytest.raises(HTTPException) as late:
        await exports.download(video, expired["id"], decision, user, db)
    assert late.value.status_code == 404
    monkeypatch.setattr(exports, "MAX_BYTES", len(file["content"].encode()) - 1)
    with pytest.raises(HTTPException) as large:
        await exports.preview(video, request, user, db)
    assert large.value.status_code == 413
