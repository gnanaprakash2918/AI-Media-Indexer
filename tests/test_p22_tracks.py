"""Cross-source paging and sequence evidence for reviewed local tracks."""

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import event

from indexer.api.routes.sequence import Sequence, Step, sequence
from indexer.api.routes.tracks import matches
from indexer.db import tables as t
from indexer.search.moments import combine
from indexer.search.track_ids import TrackRef


@pytest.mark.parametrize(
    ("query", "label", "roles", "topic", "visual"),
    [
        ("Alex", "Alex", set(), "", ""),
        ("show me Alex Rivera", "Alex Rivera", set(), "", ""),
        ("When does Alex Rivera speak?", "Alex Rivera", {"voice"}, "", ""),
        ("Alex is speaking about trains", "Alex", {"voice"}, "trains", ""),
        ("Alex on screen", "Alex", {"face"}, "", ""),
        ("Alex speaking on screen", "Alex", {"face", "voice"}, "", ""),
        ("Alex speaking while Alex is visible", "Alex", {"face", "voice"}, "", ""),
        ("Alex is both visible and talking", "Alex", {"face", "voice"}, "", ""),
        ("Alex's face and voice", "Alex", {"face", "voice"}, "", ""),
        ("Where can I see Alex?", "Alex", {"face"}, "", ""),
        ("Show Alex wearing a blue shirt", "Alex", {"face"}, "", "wearing a blue shirt"),
        (
            "Alex is holding a cup while talking about trains",
            "Alex",
            {"voice", "face"},
            "trains",
            "holding a cup",
        ),
        (
            "Alex talks about trains while wearing green",
            "Alex",
            {"voice", "face"},
            "trains",
            "wearing green",
        ),
    ],
)
def test_named_subject_and_roles(query, label, roles, topic, visual):
    from indexer.search.people import parse

    plan = parse(query)
    assert (plan.label, plan.required, plan.topic, plan.visual) == (label, roles, topic, visual)


def test_same_name_requires_same_recording_and_actual_intersection():
    from indexer.search.people import parse

    def track(video, kind, start, end, label="Alex"):
        return {
            "video_id": video,
            "kind": kind,
            "label": label,
            "fragment_id": uuid4(),
            "start_ms": start,
            "end_ms": end,
            "confidence": 1,
        }

    events = [
        track("one", "voice", 100, 2000),
        track("one", "face", 850, 1450, "ALEX"),
        track("one", "face", 2000, 2500),
        track("two", "voice", 850, 1450),
        track("one", "face", 300, 500, "Alexandra"),
    ]
    cues = [SimpleNamespace(id=uuid4(), start_ms=1150, end_ms=1700, text="the trains are late")]
    sources = [
        ("one", "A", 3000, cues, [(500, 0.95), (1200, 0.66), (1450, 0.97)], []),
        ("two", "B", 3000, [], [], []),
    ]
    hits = combine(sources, events=events, person=parse("Alex"))
    assert {(h["video_id"], h["start_ms"], h["end_ms"]) for h in hits} == {
        ("one", 850, 1450),
        ("one", 2000, 2500),
        ("two", 850, 1450),
    }
    assert set(hits[0]["matches"]) >= {"voice", "face"}
    (pair,) = combine(sources, events=events, person=parse("Alex speaking on screen"))
    assert (pair["start_ms"], pair["end_ms"]) == (850, 1450)
    (hit,) = combine(
        sources, events=events, person=parse("Alex wearing blue while talking about trains")
    )
    assert (hit["start_ms"], hit["end_ms"], hit["cue_id"]) == (1150, 1450, str(cues[0].id))
    assert hit["matches"]["frame"]["at"] == 1200
    assert not combine(sources, events=events, person=parse("Alex talking about planes"))
    cues.append(SimpleNamespace(id=uuid4(), start_ms=1500, end_ms=1900, text="planes"))
    (off_camera,) = combine(sources, events=events, person=parse("Alex talking about planes"))
    assert off_camera["start_ms"] == 1500 and "face" not in off_camera["matches"]
    assert not combine(sources, events=events, person=parse("Alex speaking about planes on screen"))


async def populate(db, user, scope, revisions):
    jobs = [uuid4() for _ in revisions]
    tracks = [uuid4() for _ in revisions]
    await db.execute(
        t.streams.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                kind="video",
                codec="fixture",
                tb_num=1,
                tb_den=1000,
                details={},
            )
            for r in revisions
        ],
    )
    await db.execute(
        t.uploads.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                principal_id=user["principal_id"],
                name_display="generated",
                size=1,
                part_size=1,
                kind="media",
                language="und",
                state="complete",
                expires_at=datetime.now(UTC),
            )
            for r in revisions
        ],
    )
    await db.execute(
        t.reviews.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                start_ms=0,
                end_ms=4000,
                decision="nonpersonal",
                reviewer=user["principal_id"],
                purpose="object",
                modality="all",
            )
            for r in revisions
        ],
    )
    await db.execute(
        t.jobs.insert(),
        [
            dict(
                **scope,
                id=j,
                revision_id=r,
                work_key=str(j),
                stage="object",
                input_version="1",
                state="committed",
            )
            for j, r in zip(jobs, revisions, strict=True)
        ],
    )
    await db.execute(
        t.tracks.insert(),
        [
            dict(
                **scope,
                id=k,
                revision_id=r,
                session_id=j,
                kind="object",
                birth_key="1",
                label="Blue box",
                state="active",
            )
            for k, j, r in zip(tracks, jobs, revisions, strict=True)
        ],
    )
    await db.execute(
        t.fragments.insert(), [fragment(scope, k, ms) for k in tracks for ms in (100, 300)]
    )
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[0], t.reviews.c.purpose == "object")
        .values(decision="unavailable")
    )
    return tracks


def fragment(scope, track, ms):
    return dict(
        **scope,
        track_id=track,
        continuity_id="0",
        start_pts=ms,
        end_pts=ms + 1,
        start_ms=ms,
        end_ms=ms + 1,
        confidence=0.9,
        method="fixture",
    )


async def test_track_pages_batch_queries_and_preserve_source_order(search_catalog):
    db, user, scope, _, videos, revisions = search_catalog
    tracks = await populate(db, user, scope, revisions)
    queries = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
    assert await matches(db, user, "object", selector="absent") == {"items": [], "more": False}
    assert len(queries) <= 2
    queries.clear()
    result = await matches(db, user, "object", selector="BOX", offset=253, limit=3)
    assert result["more"]
    assert [(item["video_id"], item["start_ms"]) for item in result["items"]] == [
        (videos[127], 300),
        (videos[128], 100),
        (videos[128], 300),
    ]
    assert len(queries) <= 12
    last = await matches(db, user, "object", selector="box", offset=256, limit=2)
    assert not last["more"] and [i["id"] for i in last["items"]] == [tracks[-1]] * 2
    spans = {videos[2]: [(98, 101)], videos[3]: [(300, 301)]}
    overlap = await matches(db, user, "object", video_ids=list(spans), spans=spans)
    assert [(i["id"], i["start_ms"]) for i in overlap["items"]] == [
        (tracks[2], 100),
        (tracks[3], 300),
    ]
    exact = await matches(db, user, "object", selector=TrackRef(tracks[2]))
    assert len(exact["items"]) == 2 and all(i["id"] == tracks[2] for i in exact["items"])
    assert not (await matches(db, user, "object", selector=TrackRef(tracks[0])))["items"]


@pytest.fixture
async def named_tracks(search_catalog):
    db, user, scope, _, _, revisions = search_catalog
    await populate(db, user, scope, revisions[:3])
    for revision in revisions[:3]:
        await db.execute(
            t.streams.insert().values(
                **scope,
                revision_id=revision,
                kind="audio",
                ordinal=1,
                codec="fixture",
                tb_num=1,
                tb_den=1000,
                details={},
            )
        )

    async def name(index, kind, label, start, end, reviewed=True):
        revision = revisions[index]
        job, track = uuid4(), uuid4()
        await db.execute(
            t.reviews.insert().values(
                **scope,
                revision_id=revision,
                start_ms=0,
                end_ms=4000,
                modality="all",
                purpose=kind,
                decision="nonpersonal",
                reviewer=user["principal_id"],
            )
        )
        await db.execute(
            t.jobs.insert().values(
                **scope,
                id=job,
                revision_id=revision,
                work_key=str(job),
                stage=kind,
                input_version="1",
                state="committed",
            )
        )
        await db.execute(
            t.tracks.insert().values(
                **scope,
                id=track,
                revision_id=revision,
                session_id=job,
                kind=kind,
                birth_key="1",
                label=label,
                state="estimated",
            )
        )
        await db.execute(
            t.fragments.insert().values(
                fragment(scope, track, start) | {"end_ms": end, "end_pts": end}
            )
        )
        if reviewed:
            await db.execute(
                t.corrections.insert().values(
                    **scope,
                    target_ref=track,
                    expected_revision=0,
                    new_revision=1,
                    action="label_track",
                    patch={"original": kind.title() + " 1", "label": label},
                    actor=user["principal_id"],
                    reason_code="reviewed",
                    idempotency_key=str(track),
                )
            )
        return track

    await name(0, "voice", "Alex Rivera", 500, 900)
    await name(1, "face", "Alex Rivera", 200, 1200)
    await name(1, "voice", "ALEX RIVERA", 750, 1800)
    await name(2, "voice", "Alex Rivera", 2200, 2800)
    await name(2, "face", "Alex Rivera", 2200, 2800, reviewed=False)
    return name


async def test_name_suggestions_are_reviewed_current_and_recording_scoped(
    search_catalog, named_tracks
):
    from indexer.api.routes.tracks import track_names

    db, user, _, _, videos, revisions = search_catalog
    await named_tracks(1, "face", "Alex Rivera", 1400, 1500)
    await named_tracks(1, "face", "Face cluster 2", 1700, 1800)
    uncertain = await named_tracks(1, "voice", "Unconfirmed", 300, 400)
    await db.execute(t.tracks.update().where(t.tracks.c.id == uncertain).values(state="uncertain"))
    await named_tracks(2, "voice", "Elsewhere", 100, 500)
    assert await track_names(videos[1], "face", user, db) == ["Alex Rivera"]
    assert await track_names(videos[1], "voice", user, db) == ["ALEX RIVERA"]
    assert await track_names(videos[0], "voice", user, db) == []
    assert await track_names(videos[2], "face", user, db) == []
    assert await track_names(videos[1], "face", user | {"principal_id": uuid4()}, db) == []
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[1], t.reviews.c.purpose == "voice")
        .values(decision="unavailable")
    )
    assert await track_names(videos[1], "voice", user, db) == []


async def test_fast_search_binds_only_authorized_reviewed_names(
    search_catalog, named_tracks, monkeypatch
):
    from indexer.api.routes import search, similar

    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    db, user, scope, generation, videos, revisions = search_catalog
    stream, part, cue = uuid4(), uuid4(), uuid4()
    media = scope | {"revision_id": revisions[1]}
    timing = {
        "start_ms": 1000,
        "end_ms": 1350,
        "start_pts": 1000,
        "end_pts": 1350,
        "continuity_id": "0",
    }
    await db.execute(
        t.streams.insert().values(
            **media,
            id=stream,
            ordinal=2,
            kind="subtitle",
            codec="srt",
            tb_num=1,
            tb_den=1000,
            details={},
        )
    )
    await db.execute(
        t.partitions.insert().values(
            **media, **timing, id=part, channel="subtitle", digest="fixture", clock_ref=stream
        )
    )
    await db.execute(
        t.observations.insert().values(
            **media,
            **timing,
            id=cue,
            partition_id=part,
            stream_id=stream,
            channel="subtitle",
            text="Three trains",
            language="en",
            uncertainty={},
            provider_key="srt",
            provenance="fixture",
        )
    )
    await db.execute(
        t.publications.insert().values(
            **scope, generation_id=generation, partition_id=part, checks={}
        )
    )

    async def run(query, ids=()):
        body = search.Search(query=query, filters=search.Filters(video_ids=ids))
        return (await search.search(body, user, db))["retrieval"]

    bare = await run("Alex Rivera")
    assert bare["person"]["channels"] == ["face", "voice"]
    assert [row["video_id"] for row in bare["items"]] == videos[1:3]
    full = await search.search(search.Search(query="Alex Rivera"), user, db)
    assert {x["kind"] for x in full["named_clips"]["items"]} == {"face", "voice"}
    pair, single = bare["items"]
    assert (pair["start_ms"], pair["end_ms"]) == (750, 1200)
    assert set(pair["matches"]) == {"face", "voice"} and set(single["matches"]) == {"voice"}
    assert len((await run("when does alex rivera speak?"))["items"]) == 2
    assert len((await run("Alex Rivera on screen"))["items"]) == 1
    assert not (await run("Alex Rivera speaking on screen", (videos[2],)))["items"]
    found = await run("Alex Rivera speaking about trains")
    (hit,) = found["items"]
    assert (hit["start_ms"], hit["end_ms"], hit["excerpt"]) == (1000, 1200, "Three trains")
    assert not (await run("Alex Rivera talking about buses"))["items"]
    assert len((await run('Alex Rivera said "Three trains"'))["items"]) == 1
    assert not (await run('Alex Rivera said "trains Three"'))["items"]
    assert not (await run("Alex"))["items"]
    assert not (await run("Alex Rivera", (videos[0],)))["items"]
    assert not (await run('"Alex Rivera"'))["items"]


async def test_sequence_track_cap_is_per_recording_and_reports_truncation(search_catalog):
    db, user, scope, _, videos, revisions = search_catalog
    tracks = await populate(db, user, scope, revisions)
    await db.execute(
        t.fragments.insert(), [fragment(scope, tracks[1], ms) for ms in range(500, 1500)]
    )
    queries = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
    body = Sequence(
        first=Step(channel="object", query="Blue"), then=Step(channel="object", query="box")
    )
    result = await sequence(body, user, db)
    assert result["partial"] and len(result["items"]) == 24
    assert result["items"][0]["video_id"] == videos[1]
    assert any(item["video_id"] == videos[2] for item in result["items"])
    assert not any(item["video_id"] == videos[0] for item in result["items"])
    # Two source pages. Each checks base access, track permissions, ownership
    # and the two independent selectors without a round trip per recording.
    assert len(queries) <= 16
    selected = await sequence(body.model_copy(update={"video_id": videos[-1]}), user, db)
    assert not selected["partial"] and len(selected["items"]) == 1
    assert selected["items"][0]["first"]["label"] == "Blue box"
    other = dict(user, principal_id=uuid4())
    assert not (await sequence(body, other, db))["items"]
    assert not (await matches(db, other, "object", selector="box"))["items"]
