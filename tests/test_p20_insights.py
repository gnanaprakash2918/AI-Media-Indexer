from uuid import uuid4

import pytest
from fastapi import HTTPException
from test_p22_relevance import publish_captions
from test_p22_tracks import populate

from indexer.api.routes import insights
from indexer.db import tables as t
from indexer.graph.insights import Observation, analyze


def cue(a, b, text, kind="subtitle", track=None):
    return Observation(id=uuid4(), start_ms=a, end_ms=b, kind=kind, text=text, track_id=track)


def test_keyword_and_topic_times_keep_every_return_and_exclude_silence():
    rows = [
        cue(100, 500, "Blue lantern, blue lantern. Projekt XZ-73"),
        cue(300, 700, "BLUE LANTERN", "ocr"),
        cue(1000, 1700, "Blue lantern on the platform"),
        cue(50000, 51000, "தமிழ் ரயில்"),
        cue(51100, 51700, "தமிழ் ரயில்"),
        cue(52000, 52100, "Blue lantern", "object"),
    ]
    result = analyze(rows, 0, 53000)
    groups = {(g.kind, g.label.casefold()): g for g in result.groups}
    phrase = groups["phrase", "blue lantern"]
    assert phrase.instances == [0, 1, 2] and phrase.covered_ms == 1300
    assert groups["keyword", "தமிழ்"].instances == [3, 4]
    assert groups["mention", "xz-73"].instances == [0]
    assert groups["object", "blue lantern"].instances == [5]
    assert [s.instances for s in result.sections] == [[0, 1, 2], [3, 4]]
    assert all(s.representative in s.instances for s in result.sections)
    assert result.sections[0].end_ms == 1700 and result.sections[1].start_ms == 50000


def test_identical_track_names_do_not_merge_people_or_overcount_duration():
    a, b = uuid4(), uuid4()
    rows = [
        cue(0, 1000, "Guest", "voice", a),
        cue(200, 600, "Guest", "voice", b),
        cue(900, 1500, "Guest", "voice", a),
    ]
    report = analyze(rows, 100, 1200)
    assert [(g.instances, g.covered_ms) for g in report.groups] == [([0, 2], 1100), ([1], 400)]
    assert not report.sections


async def test_insights_respect_corrections_language_scope_and_half_open_windows(search_catalog):
    db, user, scope, _, videos, revisions = search_catalog
    ids = await publish_captions(search_catalog, [(0, 300, "Old cue"), (300, 900, "Later")], "ta")
    await db.execute(
        t.corrections.insert().values(
            **scope,
            target_ref=ids[0],
            expected_revision=0,
            new_revision=1,
            action="subtitle",
            patch={"text": "தமிழ் ரயில்"},
            actor=user["principal_id"],
            reason_code="fixture",
            idempotency_key=uuid4().hex,
        )
    )
    report = await insights.video_insights(videos[0], user=user, db=db, end_ms=300)
    assert report.revision_id == revisions[0]
    assert [(row.text, row.version) for row in report.observations] == [("தமிழ் ரயில்", 1)]
    assert any(g.kind == "language" and g.label == "ta" for g in report.groups)
    assert "Old cue" not in report.model_dump_json()
    assert not (await insights.video_insights(videos[1], user=user, db=db)).observations
    for actor in (dict(user, epoch=1), dict(user, library_id=uuid4())):
        with pytest.raises(HTTPException) as error:
            await insights.video_insights(videos[0], user=actor, db=db)
        assert error.value.status_code == 404
    with pytest.raises(HTTPException) as error:
        await insights.video_insights(videos[0], user=user, db=db, start_ms=300, end_ms=300)
    assert error.value.status_code == 422


async def test_insights_show_only_reviewed_current_owned_tracks(search_catalog):
    db, user, scope, _, videos, revisions = search_catalog
    await populate(db, user, scope, revisions[:2])
    denied = await insights.video_insights(videos[0], user=user, db=db)
    assert not denied.observations
    report = await insights.video_insights(videos[1], user=user, db=db)
    assert [(g.label, g.instances) for g in report.groups] == [("Blue box", [0, 1])]
    for actor in (dict(user, principal_id=uuid4()), dict(user, role="viewer")):
        assert not (await insights.video_insights(videos[1], user=actor, db=db)).observations
    await db.execute(t.jobs.update().where(t.jobs.c.revision_id == revisions[1]).values(epoch=1))
    assert not (await insights.video_insights(videos[1], user=user, db=db)).observations


async def test_insight_limit_is_explicit_and_can_be_resolved_with_a_time_range(
    search_catalog, monkeypatch
):
    db, user, _, _, videos, _ = search_catalog
    await publish_captions(search_catalog, [(0, 300, "First"), (300, 700, "Second")], "en")
    monkeypatch.setattr(insights, "ROW_LIMIT", 1)
    with pytest.raises(HTTPException) as error:
        await insights.video_insights(videos[0], user=user, db=db)
    assert error.value.status_code == 413
    tail = await insights.video_insights(videos[0], user=user, db=db, start_ms=300)
    assert [row.text for row in tail.observations] == ["Second"]
