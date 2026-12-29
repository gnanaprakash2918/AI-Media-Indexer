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


async def test_incomplete_index_is_scoped_to_the_current_owner_and_grants(search_catalog):
    from indexer.api.routes.search import Search, include_coverage
    from indexer.api.routes.stats import analysis_gaps

    db, user, _, _, videos, revisions = search_catalog
    await populate(
        db, user, {"library_id": user["library_id"], "tenant_id": user["tenant_id"]}, revisions[:3]
    )
    await db.execute(
        t.jobs.update().where(t.jobs.c.revision_id == revisions[1]).values(state="failed")
    )
    await db.execute(
        t.jobs.update().where(t.jobs.c.revision_id == revisions[2]).values(state="ready")
    )
    query = Search(query="blue suitcase")
    gaps = await analysis_gaps(db, user, ())
    assert gaps == {"indexing": ["object"], "needs_attention": ["object"]}
    assert await analysis_gaps(db, user, (videos[0],)) == {}
    assert await analysis_gaps(db, user, (videos[2],)) == {"indexing": ["object"]}
    assert await analysis_gaps(db, user | {"principal_id": uuid4()}, ()) == {}
    assert await analysis_gaps(db, user | {"role": "viewer"}, ()) == {}
    assert await analysis_gaps(db, user | {"epoch": 1}, ()) == {}
    result = include_coverage({"state": "complete", "coverage": {"matching_cues": 1}}, query, gaps)
    assert result["state"] == "partial"
    assert result["coverage"] == {**gaps, "matching_cues": 1, "complete_for_indexed_scope": False}
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[1])
        .values(decision="unavailable")
    )
    assert await analysis_gaps(db, user, ()) == {"indexing": ["object"]}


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
        ("alex walking out of the bus", "alex", {"face"}, "", "walking out of the bus"),
        ("Alex steps out of a taxi", "Alex", {"face"}, "", "steps out of a taxi"),
        ("Alex getting out of the car", "Alex", {"face"}, "", "getting out of the car"),
        ("Alex exited the lift", "Alex", {"face"}, "", "exited the lift"),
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


@pytest.mark.parametrize(
    "predicate",
    [
        "entering a room",
        "picking up a book",
        "picked up a book",
        "danced",
        "hugging a friend",
        "opens the door",
        "walking into the house",
        "pouring tea",
        "unfurls a crimson banner",
        "pirouette",
    ],
)
async def test_action_vocabulary_is_open(predicate, search_catalog, named_tracks):
    from indexer.api.routes.similar import reviewed_mentions
    from indexer.providers.prompts.scene_v1 import Intent

    db, user, _, _, videos, _ = search_catalog
    masked = await reviewed_mentions(db, user, "Alex " + predicate, (videos[1],))
    assert masked.text == "PERSON_1 " + predicate
    subject = masked.subject(Intent(kind="motion", visual=predicate).checked(masked.text))
    assert subject.resolved_face and subject.visual == predicate


async def test_action_participants_are_resolved_in_scope(search_catalog, named_tracks):
    from indexer.api.routes.similar import reviewed_mentions
    from indexer.providers.prompts.scene_v1 import Intent

    db, user, _, _, videos, _ = search_catalog
    await named_tracks(1, "face", "Sam Patel", 800, 1400)
    masked = await reviewed_mentions(db, user, "Alex hugging Sam", (videos[1],))
    assert masked.text == "PERSON_1 hugging PERSON_2"
    sub = masked.subject(Intent(kind="motion", visual="hugging"))
    assert sub.pair == ("alex rivera", "sam patel") and sub.visual == "hugging"
    ordinary = await reviewed_mentions(db, user, "Alex hugging a friend", (videos[1],))
    assert ordinary.names == ("alex rivera",) and ordinary.text == "PERSON_1 hugging a friend"


@pytest.mark.parametrize("review", [False, True])
async def test_action_peaks_use_the_actual_face_clock_before_suppression(
    search_catalog, named_tracks, monkeypatch, review
):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from indexer.api.routes import similar

    db, user, scope, _, videos, revisions = search_catalog
    track = await named_tracks(1, "face", "River Park", 400, 3800)
    fragment_id = await db.scalar(select(t.fragments.c.id).where(t.fragments.c.track_id == track))
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=fragment_id,
                pts=ms * 90,
                box={"tb": [1, 90000], "xyxy": [0.1, 0.2, 0.3, 0.4]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for ms in [600, 2400, 2600, 2900]
        ],
    )
    # All four samples fall in the same suppression window. The strongest
    # sample is interpolated, and the runner-up cannot support motion.
    frames = [(600, 0.94), (800, 0.97), (2600, 0.91), (2900, 0.84)]
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="scene"))
    monkeypatch.setattr(similar, "visual_batch", AsyncMock(return_value={revisions[1]: frames}))
    query = "River dancing"
    sub = await similar.reviewed_subject(db, user, query, (videos[1],))
    result = await similar.multimodal(
        similar.Related(query=query),
        user,
        db,
        subject=sub,
        video_ids=(videos[1],),
        limit=1,
        for_review=review,
        use_reranker=False,
    )
    hit = result["items"][0]
    assert hit["matches"]["frame"]["at"] == (2600 if review else 600)
    assert hit["matches"]["frame"]["score"] == (0.91 if review else 0.94)


def test_scene_playback_uses_only_model_selected_clip_ids():
    from indexer.providers.prompts.scene_v1 import Check
    from indexer.search.nearby import scene_samples

    times = [100, 3200, 3550, 4100, 4400, 4900, 5400, 6300, 8600]
    windows = scene_samples(times, 4400, 9800, 3)
    assert all(start <= tick < end for start, end, ticks in windows for tick in ticks)
    assert any(4400 in ticks for _, _, ticks in windows)
    assert not scene_samples(times, 3500, 9800, 3)
    assert Check(observation="motion", supported=True, first=2, last=3).span(windows, 4400) == (
        2000,
        8000,
    )
    for first, last in [(1, 4), (3, 2), (1, 1)]:
        with pytest.raises(ValueError):
            Check(observation="motion", supported=True, first=first, last=last).span(windows, 4400)


def test_two_visual_subjects_keep_the_action_separate():
    from indexer.search.people import parse

    for query in (
        "river and sam performing rituals",
        "Show me river & sam are performing rituals",
        "Where were river and sam performing rituals?",
    ):
        plan = parse(query)
        assert plan.pair == ("river", "sam")
        assert plan.required == {"face"}
        assert plan.visual == "performing rituals"
    assert parse("Alex Rivera and Sam Lee together").pair == ("Alex Rivera", "Sam Lee")
    for action in (
        "kissing each other",
        "kiss",
        "are kissing",
        "embracing",
        "juggling orange balls",
    ):
        subjects = parse(f"river and sam {action}")
        assert subjects.pair == ("river", "sam")
        assert subjects.visual == action.removeprefix("are ")
    assert parse("Alex Rivera and Sam Fleming").pair == ("Alex Rivera", "Sam Fleming")
    for query, scene in (
        (
            "Can you show me the scenes where River and Sam are repairing a bicycle while wearing gloves?",
            "repairing a bicycle while wearing gloves",
        ),
        (
            "Find a clip of River and Sam both unfurling a flag next to a red car",
            "unfurling a flag next to a red car",
        ),
        ("Where do River and Sam assemble a tent under a tree?", "assemble a tent under a tree"),
        (
            "River and Sam were carving wood and exchanging tools",
            "carving wood and exchanging tools",
        ),
    ):
        request = parse(query)
        assert request.pair == ("River", "Sam") and request.visual == scene
    assert parse("alex and rivera and sam lee").pair == ("alex rivera", "sam lee")
    assert parse("alex and rivera and sam lee performing rituals").visual == "performing rituals"
    for query in ("alex rivera and sam lee", "alex & sam lee", "Alex Rivera and Sam"):
        pair = parse(query)
        assert pair.pair and pair.required == {"face"} and not pair.visual
    for query in ("rock and roll", "a dog and a cat playing", "River holding red and blue flags"):
        assert not parse(query).pair
    assert parse('"River and Sam performing rituals"') is None
    assert parse("River without Sam performing rituals") is None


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


def test_semantic_voice_topic_requires_current_unambiguous_turn_and_stays_a_suggestion():
    from dataclasses import replace

    from indexer.search import explain
    from indexer.search.people import Person

    person = Person("R", frozenset({"voice"}), topic="railway")
    event = {
        "video_id": "v",
        "kind": "voice",
        "label": "R",
        "fragment_id": "turn",
        "start_ms": 200,
        "end_ms": 900,
    }
    cues = [
        SimpleNamespace(id=uuid4(), start_ms=a, end_ms=b, text="Taking the train")
        for a, b in [(0, 400), (900, 1200)]
    ]
    vectors = [(cue.start_ms, score, cue.id) for cue, score in zip(cues, [0.8, 0.95], strict=True)]
    sources = [("v", "V", 1200, cues, [], vectors)]
    (hit,) = combine(sources, events=[event], person=person)
    assert (hit["start_ms"], hit["end_ms"]) == (200, 400)
    assert set(hit["matches"]) == {"voice", "transcript"}
    assert explain.combined(hit)["confidence"] == 1
    assert [v["source"] for v in explain.combined(hit)["votes"]] == ["transcript"]
    assert not combine(sources, events=[event], person=replace(person, quoted=True))
    assert not combine(sources, events=[dict(event, overlap=True)], person=person)
    assert not combine(sources, events=[dict(event, label="someone else")], person=person)


def test_named_windows_skip_unrelated_turns_and_captions():
    from indexer.search.people import ROLES, Person, windows

    comparisons = 0

    class Tick(int):
        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return int(self) < int(other)

    count = 256
    events = [
        {"kind": kind, "label": "Alex", "start_ms": Tick(i), "end_ms": Tick(i + 1)}
        for i in range(count)
        for kind in ("face", "voice")
    ]
    cues = [
        SimpleNamespace(start_ms=Tick(i), end_ms=Tick(i + 1), text="train") for i in range(count)
    ]
    # A single long turn must not force a full scan of the short ones for every face.
    events.append({"kind": "voice", "label": "Alex", "start_ms": Tick(0), "end_ms": Tick(count)})
    person = Person("Alex", ROLES, topic="train")
    assert len(list(windows(person, events, cues))) == 2 * count
    assert comparisons < 96 * count


def test_named_windows_match_nested_loop_order_for_tied_and_unsorted_evidence():
    from indexer.search.people import ROLES, Person, windows

    intervals = [(10, 18), (3, 8), (0, 20), (3, 8), (8, 10), (2, 4)]
    events = [
        {"kind": kind, "label": "Alex", "start_ms": a, "end_ms": b, "fragment_id": i}
        for i, (a, b) in enumerate(intervals)
        for kind in ("face", "voice")
    ]
    cues = [
        SimpleNamespace(id=i, start_ms=a, end_ms=b, text="train" if i != 2 else "bus")
        for i, (a, b) in enumerate(reversed(intervals))
    ]
    person = Person("Alex", ROLES, topic="train", quoted=True)
    expected = []
    for face in events[::2]:
        for voice in events[1::2]:
            for cue in cues:
                start = max(face["start_ms"], voice["start_ms"], cue.start_ms)
                end = min(face["end_ms"], voice["end_ms"], cue.end_ms)
                if start < end and "train" in cue.text:
                    expected.append((start, end, (face, voice), cue))
    assert list(windows(person, events, cues)) == expected


def test_earliest_matching_labels_cannot_displace_a_stronger_visual_match():
    from indexer.search.people import parse

    frames = [(n * 1000, n / 10) for n in range(1, 5)]
    events = [
        {
            "kind": "face",
            "video_id": "one",
            "label": "River and Sam",
            "start_ms": at,
            "end_ms": at + 500,
            "observed": {at},
            "faces": [{"text": name, "fragment_id": uuid4()} for name in ("River", "Sam")],
        }
        for at, _ in frames
    ]
    hits = combine(
        [("one", "Test", 5000, [], frames, [])],
        events=events,
        person=parse("River and Sam waving"),
        limit=2,
    )
    assert [h["matches"]["frame"]["at"] for h in hits] == [4000, 3000]


def test_long_shared_interval_keeps_distinct_peaks_without_a_duplicate_or_gap():
    from indexer.search.people import parse

    pair = {
        "video_id": "one",
        "kind": "face",
        "label": "River and Sam",
        "start_ms": 0,
        "end_ms": 12000,
        "observed": {1000, 1050, 7500, 9500},
        "faces": [{"text": name, "fragment_id": uuid4()} for name in ("River", "Sam")],
    }
    frames = [(1000, 0.8), (1050, 0.79), (4400, 1.0), (7500, 0.9), (9500, -0.2)]
    rows = combine(
        [("one", "Fixture", 12000, [], frames, [])],
        events=[pair],
        person=parse("River and Sam waving"),
    )
    assert [r["matches"]["frame"]["at"] for r in rows] == [7500, 1000]
    assert rows[0]["id"] != rows[1]["id"]
    assert rows[1]["end_ms"] <= rows[0]["start_ms"]
    for row in rows:
        assert row["start_ms"] <= row["matches"]["face"]["at"] < row["end_ms"]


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


async def test_reviewed_labels_bound_unfamiliar_predicates_in_scope(search_catalog, named_tracks):
    from indexer.api.routes.similar import reviewed_subject

    db, user, _, _, videos, _ = search_catalog
    await named_tracks(1, "face", "Sam Lee", 700, 1550)
    for scene in (
        "open gifts while standing by a tree",
        "celebrate together at a concert",
        "dance together on stage",
        "pack suitcases in a crowded station",
        "juggling",
    ):
        for names in ("alex and sam", "Alex Rivera & Sam Lee"):
            resolved = await reviewed_subject(db, user, f"{names} {scene}", ())
            assert resolved.pair and tuple(s.lower() for s in resolved.pair) == (
                "alex rivera",
                "sam lee",
            )
            assert resolved.visual == scene
    for words in (
        "Alex and Sam Smith dancing",
        "Alex and Sam Fleming",
        "Alex and sam smith dancing",
    ):
        resolved = await reviewed_subject(db, user, words, ())
        assert resolved.pair[1].lower() != "sam lee"
    await named_tracks(2, "face", "Sam West", 1000, 2000)
    query = "alex and sam dance together on stage"
    ambiguous = await reviewed_subject(db, user, query, ())
    assert ambiguous.pair == ("alex rivera", "sam")
    scoped = await reviewed_subject(db, user, query, (videos[1],))
    assert scoped.pair == ("alex rivera", "sam lee")
    assert not await reviewed_subject(db, user, "Alex and Sam sing then walk", ())
    assert not (await reviewed_subject(db, user, "rock and roll", ())).pair


def test_exit_requires_sustained_visual_support_before_a_new_appearance():
    from indexer.search.nearby import leading_sequences

    frames = [(600, 0.99), (5300, 0.73), (6000, 0.64), (4900, 0.95), (7100, 0.99)]
    assert list(leading_sequences([6400, 6600], frames)) == [(4900, 5300, 0.73, 6400)]
    assert not list(leading_sequences([6400], frames))
    assert not list(leading_sequences([6400, 7700], frames))
    assert not list(leading_sequences([4900, 6400, 6600], frames))
    assert not list(leading_sequences([7100, 7300], frames))
    assert not list(leading_sequences([6400, 6600], [(1000, 0.9), (1500, 0.8), (1800, 0.7)]))


async def test_single_action_name_requires_unique_reviewed_label_in_scope(
    search_catalog, named_tracks
):
    from fastapi import HTTPException

    from indexer.api.routes.similar import reviewed_subject

    db, user, _, _, videos, _ = search_catalog
    prompt = "alex walking out of the bus"
    assert (await reviewed_subject(db, user, prompt, ())).label.lower() == "alex rivera"
    assert (await reviewed_subject(db, user, "Alex", ())).label == "Alex"
    assert (await reviewed_subject(db, user, prompt, (videos[2],))).label == "alex"
    await named_tracks(2, "face", "Alex West", 100, 700)
    with pytest.raises(HTTPException) as conflict:
        await reviewed_subject(db, user, prompt, ())
    assert conflict.value.status_code == 422
    scoped = await reviewed_subject(db, user, prompt, (videos[1],))
    assert scoped.label.lower() == "alex rivera"
    await named_tracks(1, "face", "Alex", 2200, 3000)
    assert (await reviewed_subject(db, user, prompt, ())).label.lower() == "alex"


@pytest.mark.parametrize("mode", ["fast", "accurate"])
@pytest.mark.usefixtures("without_local_planner")
async def test_named_exit_recovers_lead_in_without_claiming_face_overlap(
    search_catalog, named_tracks, monkeypatch, mode
):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from indexer.api.routes import agent, search, similar

    db, user, scope, _, videos, revisions = search_catalog
    track = await named_tracks(1, "face", "Alex Rivera", 3200, 3950)
    fragment_id = await db.scalar(select(t.fragments.c.id).where(t.fragments.c.track_id == track))
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=fragment_id,
                pts=ms * 90,
                box={"tb": [1, 90000], "xyxy": [0.1, 0.2, 0.3, 0.4]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for ms in (3200, 3400, 3600)
        ],
    )
    # A stronger isolated image and a later appearance are both distractors.
    # This fixture must stay inside its outer rollback even on a routing regression.
    monkeypatch.setattr(type(db), "commit", AsyncMock(side_effect=AssertionError("fixture commit")))
    frames = [(100, 0.99), (1300, 0.82), (1900, 0.93), (2600, 0.88), (3400, 0.2)]
    prompt = AsyncMock(return_value="scene")
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "question_vector", prompt)
    monkeypatch.setattr(similar, "visual_batch", AsyncMock(return_value={revisions[1]: frames}))
    monkeypatch.setattr(agent.grounding, "available", lambda: False)
    monkeypatch.setattr(agent, "renew", AsyncMock())
    monkeypatch.setattr(agent, "hydrate", AsyncMock())

    async def run(query="alex walking out of the bus", language=None):
        return await search.search(
            search.Search(
                query=query,
                mode=mode,
                limit=1,
                rerank=False,
                filters=search.Filters(video_ids=(videos[1],), language=language),
            ),
            user,
            db,
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        )

    result = await run()
    prompt.assert_awaited_once_with("walking out of the bus")
    (hint,) = result["nearby"]
    assert (hint["start_ms"], hint["frame_ms"], hint["observations"]) == (
        1300,
        1900,
        [{"label": "Alex Rivera", "at": 3200}],
    )
    assert hint["video_id"] == videos[1] and 3200 < hint["end_ms"] <= 4000
    assert "confidence" not in hint and not result["answer"]
    if mode == "fast":
        (hit,) = result["retrieval"]["items"]
        assert hit["matches"]["frame"]["at"] == 3400
    else:
        assert not result["agent"]["answer"]
        assert result["agent"]["items"][0]["frame_ms"] == 3400
    # The fixture gives both queries exactly the same vector scores. Changing
    # the verb alone cannot enable a special recovery path.
    assert (await run("Alex Rivera walking next to the bus"))["nearby"] == [hint]
    assert not (await run(language="fr")).get("nearby")
    frames.remove((1900, 0.93))
    assert not (await run()).get("nearby")
    frames.append((1900, 0.93))
    await db.execute(
        t.detections.delete().where(
            t.detections.c.fragment_id == fragment_id, t.detections.c.pts > 3200 * 90
        )
    )
    assert not (await run()).get("nearby")


@pytest.mark.parametrize("who", ["Alex Rivera", "Alex and Sam"])
async def test_visual_search_ranks_late_appearances_before_limiting(
    search_catalog, named_tracks, monkeypatch, who
):
    from unittest.mock import AsyncMock

    from indexer.api.routes import search, similar

    db, user, scope, _, videos, revisions = search_catalog
    tracks = [await named_tracks(1, "face", label, 1300, 1350) for label in ("Alex Rivera", "Sam")]
    times = list(range(1500, 3700, 20))
    rows = [dict(fragment(scope, track, ms), id=uuid4()) for track in tracks for ms in times]
    await db.execute(t.fragments.insert(), rows)
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=row["id"],
                pts=row["start_ms"],
                box={"tb": [1, 1000]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for row in rows
        ],
    )
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="scene"))
    frames = [(ms, (i + 1) / len(times)) for i, ms in enumerate(times)]
    monkeypatch.setattr(similar, "visual_batch", AsyncMock(return_value={revisions[1]: frames}))
    result = await search.search(
        search.Search(
            query=who + " carrying a blue umbrella",
            limit=3,
            filters=search.Filters(video_ids=(videos[1],)),
        ),
        user,
        db,
    )
    retrieval = result["retrieval"]
    assert retrieval["has_more"]
    assert [h["matches"]["frame"]["at"] for h in retrieval["items"]] == times[-3:][::-1]


@pytest.mark.usefixtures("without_local_planner")
async def test_two_faces_are_a_filter_before_visual_ranking(
    search_catalog, named_tracks, monkeypatch
):
    from unittest.mock import AsyncMock

    from fastapi import HTTPException
    from sqlalchemy import select

    from indexer.api.routes import agent, multimodal, search, similar

    db, user, scope, _, videos, revisions = search_catalog
    await named_tracks(1, "face", "Sam", 700, 1550)
    await named_tracks(1, "face", "Sam", 1000, 1100)
    await named_tracks(1, "face", "Sam", 1200, 1900)  # touches the exclusive end
    await named_tracks(2, "face", "Sam", 2200, 2600)  # only voice and unreviewed face
    await named_tracks(1, "face", "Alex Rivera", 2400, 2900)
    second = await named_tracks(1, "face", "SAM", 2500, 3600)
    # One high-scoring frame falls inside both fragments but only one
    # face was observed there. The strongest shared sample must win.
    fragments = await db.execute(
        select(t.fragments.c.id, t.fragments.c.start_ms)
        .join(t.tracks, t.tracks.c.id == t.fragments.c.track_id)
        .where(t.tracks.c.revision_id == revisions[1], t.tracks.c.kind == "face")
    )
    samples = {200: [700, 900, 1050], 700: [700], 1000: [1050], 2400: [2600], 2500: [2600]}
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=fragment,
                pts=ms * 90,
                box={"tb": [1, 90000]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for fragment, start in fragments
            for ms in samples.get(start, ())
        ],
    )
    encoded = []

    async def encode(query):
        encoded.append(query)
        return "visual"

    async def frames(db, user, ids, visual):
        assert set(ids) == {revisions[1]}
        return {revisions[1]: [(400, 0.99), (700, 0.1), (900, 0.95), (1200, 0.96), (2600, 0.52)]}

    monkeypatch.setattr(similar, "enabled", lambda *args: True)
    monkeypatch.setattr(similar, "question_vector", encode)
    monkeypatch.setattr(similar, "visual_batch", frames)
    body = search.Search(query="alex rivera and sam performing rituals")
    response = await search.search(body, user, db)
    result = response["retrieval"]
    assert encoded == ["performing rituals"]
    assert result["person"]["pair"] == ["Alex Rivera", "Sam"]
    assert not result["visual"] and not response["items"] and not response["citations"]
    assert not response.get("named_clips") and not response.get("overlap_clips")
    assert [(r["start_ms"], r["end_ms"], r["matches"]["frame"]["at"]) for r in result["items"]] == [
        (2500, 2900, 2600),
        (700, 1200, 700),
    ]
    for hit in result["items"]:
        assert hit["video_id"] == videos[1]
        assert hit["explanation"]["confidence"] == 1
        assert hit["explanation"]["reason"] == "face_scene"
        assert [vote["source"] for vote in hit["explanation"]["votes"]] == ["frame"]
        assert len(hit["matches"]["face"]["faces"]) == 2
    await multimodal.check_edits(db, user, response)
    # Ask AI must not discard the conjunction in its keyword rewrite or
    # ask a model to identify people when selecting evidence.
    hydrate = AsyncMock()
    monkeypatch.setattr(agent.grounding, "available", lambda: False)
    monkeypatch.setattr(agent, "hydrate", hydrate)
    monkeypatch.setattr(agent, "renew", AsyncMock())
    answer = await agent.run_agent(agent.Question(question=body.query), None, user, db, None)
    assert answer["strategy"] == "track" and answer["answer"] is None
    assert [h["frame_ms"] for h in answer["items"]] == [2600, 700]
    assert all(len(h["_supports"]) == 2 for h in hydrate.await_args.args[3])
    assert encoded.pop() == "performing rituals"
    for query in (
        "alex rivera and sam",
        "alex rivera & sam",
        "alex and sam",
        "Alex and Sam together",
    ):
        direct = await search.search(search.Search(query=query), user, db)
        assert not direct["items"] and not direct.get("overlap_clips")
        assert not direct["retrieval"]["visual"]
        assert direct["retrieval"]["person"]["pair"] == ["Alex Rivera", "Sam"]
        assert {row["video_id"] for row in direct["retrieval"]["items"]} == {videos[1]}
        reply = await agent.run_agent(agent.Question(question=query), None, user, db, None)
        assert reply["strategy"] == "track"
        assert {row["video_id"] for row in reply["items"]} == {videos[1]}
    short = await search.search(search.Search(query="alex and sam performing rituals"), user, db)
    assert short["retrieval"]["person"]["pair"] == ["Alex Rivera", "Sam"]
    assert short["retrieval"]["items"] == result["items"]
    assert encoded.pop() == "performing rituals"
    details = "repairing a bicycle next to a yellow storefront " * 3 + "while wearing blue gloves"
    long = await search.search(search.Search(query="Alex and Sam are " + details), user, db)
    assert encoded.pop() == details
    assert long["retrieval"]["person"]["pair"] == ["Alex Rivera", "Sam"]
    assert long["retrieval"]["query_shortened"] is False
    for mode in ("fast", "accurate"):
        body_with_action = search.Search(query="alex and sam kissing each other", mode=mode)
        checked = await search.search(
            body_with_action,
            user,
            db,
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        )
        assert encoded.pop() == "kissing each other"
        if mode == "fast":
            assert checked["retrieval"]["person"]["pair"] == ["Alex Rivera", "Sam"]
            assert checked["retrieval"]["person"]["visual"] == "kissing each other"
        else:
            assert checked["agent"]["strategy"] == "track"
            assert (
                checked["agent"]["answer"] is None and "verifier" in checked["agent"]["limitations"]
            )
            assert [row["frame_ms"] for row in checked["agent"]["items"]] == [2600, 700]
    assert encoded == ["performing rituals"]
    await db.execute(t.tracks.update().where(t.tracks.c.id == second).values(label="Changed"))
    with pytest.raises(HTTPException) as exc:
        await multimodal.check_edits(db, user, response)
    assert exc.value.status_code == 409

    for query in (
        "Alex Rivera and Nobody dancing",
        "Missing and Unknown performing rituals",
        "alex rivera and anita lee",
        "alex rivera and missing",
        "missing and sam",
        "alex and rivera and sam lee",
    ):
        absent = await search.search(search.Search(query=query), user, db)
        assert not absent["retrieval"]["items"] and not absent["retrieval"]["visual"]
        assert absent["retrieval"]["person"]["pair"]
    limited = body.model_copy(update={"filters": search.Filters(video_ids=(videos[2],))})
    assert not (await search.search(limited, user, db))["retrieval"]["items"]
    english = body.model_copy(update={"filters": search.Filters(language="en")})
    assert not (await search.search(english, user, db))["retrieval"]["items"]
    assert not (await search.search(body, user | {"principal_id": uuid4()}, db))["retrieval"][
        "items"
    ]
    assert encoded == ["performing rituals"]
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    unavailable = await search.search(body, user, db)
    assert not unavailable["retrieval"]["items"]
    assert unavailable["state"] == "partial" and unavailable["retrieval"]["missing"] == ["visual"]
    both = await search.search(search.Search(query="Alex Rivera and Sam together"), user, db)
    items = both["retrieval"]["items"]
    assert [item["matches"]["face"]["at"] for item in items] == [700, 1050]
    item = items[0]
    assert item["explanation"]["confidence"] == 2
    assert item["explanation"]["reason"] == "face_pair"

    # A shared first name must never merge distinct reviewed labels. Scope
    # is applied before resolving full names, and uncertain tracks do not count.
    other = await named_tracks(2, "face", "Alex Ridge", 2800, 3000)
    brief = search.Search(query="alex and sam")
    ambiguous = await search.search(brief, user, db)
    assert ambiguous["retrieval"]["items"] == [] and not ambiguous["retrieval"]["visual"]
    scoped = brief.model_copy(update={"filters": search.Filters(video_ids=(videos[1],))})
    assert (await search.search(scoped, user, db))["retrieval"]["items"] == items
    await db.execute(t.tracks.update().where(t.tracks.c.id == other).values(state="uncertain"))
    assert (await search.search(brief, user, db))["retrieval"]["items"] == items


@pytest.mark.parametrize(
    ("query", "role"),
    [
        ("face of Alex Rivera", "face"),
        ("voice of Alex Rivera", "voice"),
        ("Alex Rivera audio", "voice"),
    ],
)
async def test_accurate_explicit_role_uses_the_saved_label(
    search_catalog, named_tracks, query, role, monkeypatch
):
    from indexer.api.routes import search, similar

    db, user, _, _, videos, _ = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    result = await search.search(
        search.Search(query=query, mode="accurate", filters=search.Filters(video_ids=(videos[1],))),
        user,
        db,
    )
    ranked = result["retrieval"]
    assert ranked["person"]["required"] == [role]
    assert ranked["items"] and all(role in row["matches"] for row in ranked["items"])


@pytest.mark.usefixtures("without_local_planner")
async def test_accurate_audio_returns_sound_and_rechecks_face_and_voice_context(
    search_catalog, named_tracks, monkeypatch
):
    from unittest.mock import AsyncMock

    from indexer.api.routes import agent, search, similar

    db, user, _, _, videos, revisions = search_catalog
    await named_tracks(1, "sound", "Applause", 800, 1200, False)
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    monkeypatch.setattr(agent, "renew", AsyncMock())
    monkeypatch.setattr(
        agent, "reviewed", AsyncMock(return_value=SimpleNamespace(revision_id=revisions[1]))
    )
    result = await search.search(
        search.Search(
            query="hear applause", mode="accurate", filters=search.Filters(video_ids=(videos[1],))
        ),
        user,
        db,
        request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
    )
    (row,) = result["agent"]["items"]
    assert (
        row["channel"] == "sound" and row["label"] == "Applause" and not result["agent"]["answer"]
    )
    assert [t["kind"] for t in row["tracks"]] == ["face", "voice"]
    assert row["tracks"][0] == {
        "kind": "face",
        "label": "Alex Rivera",
        "start_ms": 200,
        "end_ms": 1200,
    }
    assert "_supports" not in row and "revision_id" not in row


async def test_accurate_context_joins_only_the_played_moment_and_authorized_recording(
    search_catalog, named_tracks
):
    from indexer.search.track_queries import attach_tracks

    db, user, _, _, videos, revisions = search_catalog
    await named_tracks(1, "sound", "Applause", 800, 1200, False)
    await named_tracks(1, "voice", "Outside", 1200, 2000)
    await named_tracks(2, "face", "Other recording", 800, 1200)
    await named_tracks(1, "face", "Earlier", 500, 800)

    async def run(actor):
        base = {
            "video_id": videos[1],
            "revision_id": revisions[1],
            "start_ms": 500,
            "end_ms": 3000,
            "clip_start_ms": 0,
            "channel": "frame",
            "frame_ms": 800,
        }
        hits = [base, dict(base, frame_ms=1200), dict(base, frame_ms=2500)]
        await attach_tracks(db, actor, hits)
        return [{(t["kind"], t["label"]) for t in hit.get("tracks", [])} for hit in hits]

    first, second, empty = await run(user)
    assert first == {("voice", "ALEX RIVERA"), ("face", "Alex Rivera"), ("sound", "Applause")}
    assert second == {("voice", "ALEX RIVERA"), ("voice", "Outside")} and not empty
    assert not any(await run(user | {"principal_id": uuid4()}))
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[1], t.reviews.c.purpose == "voice")
        .values(decision="unavailable")
    )
    assert not any(await run(user))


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


@pytest.fixture
async def subtitle_window(search_catalog, named_tracks):
    db, _user, scope, generation, _videos, revisions = search_catalog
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
    return cue


@pytest.mark.parametrize("mode", ["fast", "accurate"])
@pytest.mark.usefixtures("without_local_planner")
async def test_nearby_scene_is_only_manual_review_with_recent_shared_evidence(
    search_catalog, named_tracks, monkeypatch, mode
):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from indexer.api.routes import agent, search, similar

    db, user, scope, _, videos, revisions = search_catalog
    await named_tracks(1, "face", "Sam", 300, 1100)
    later = await named_tracks(1, "face", "Sam", 2900, 3200)
    await named_tracks(1, "face", "Alex Rivera", 3300, 3800)
    rows = await db.execute(
        select(t.fragments.c.id, t.fragments.c.start_ms)
        .join(t.tracks)
        .where(t.tracks.c.revision_id == revisions[1], t.tracks.c.kind == "face")
    )
    times = {200: [500], 300: [500], 2900: [3100], 3300: [3400]}
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=f,
                pts=ms,
                box={"tb": [1, 1000]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for f, begin in rows
            for ms in times[begin]
        ],
    )
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="scene"))
    frames = [(500, 0.43), (1700, 0.97), (3200, 0.88), (3700, 0.96)]
    monkeypatch.setattr(similar, "visual_batch", AsyncMock(return_value={revisions[1]: frames}))
    monkeypatch.setattr(agent.grounding, "available", lambda: False)
    monkeypatch.setattr(agent, "renew", AsyncMock())
    monkeypatch.setattr(agent, "hydrate", AsyncMock())

    async def run(query="Alex and Sam waving", video=videos[1]):
        return await search.search(
            search.Search(query=query, mode=mode, filters=search.Filters(video_ids=(video,))),
            user,
            db,
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        )

    result = await run()
    hits = result["retrieval" if mode == "fast" else "agent"]["items"]
    assert len(hits) == 1
    assert (hits[0]["matches"]["frame"]["at"] if mode == "fast" else hits[0]["frame_ms"]) == 500
    (hint,) = result["nearby"]
    assert (hint["frame_ms"], hint["shared_ms"]) == (3200, 500)
    assert hint["video_id"] == videos[1] and "confidence" not in hint
    assert not result["answer"]
    assert "rerank" in hits[0]["explanation"]
    from indexer.api.routes import multimodal

    refine = AsyncMock()
    monkeypatch.setattr(multimodal, "refine", refine)
    stages = []
    direct = await search.collected(
        search.Search(
            query="Alex and Sam waving",
            mode=mode,
            rerank=False,
            filters=search.Filters(video_ids=(videos[1],)),
        ),
        user,
        db,
        SimpleNamespace(report=stages.append),
        SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
    )
    raw = direct["retrieval" if mode == "fast" else "agent"]["items"]
    assert len(raw) == 1 and "rerank" not in raw[0]["explanation"]
    assert "rerank" not in stages and "fusion" in stages
    assert direct["nearby"] == result["nearby"]
    refine.assert_not_awaited()
    assert not (await run(video=videos[2])).get("nearby")
    assert not (await run("Alex and Sam together")).get("nearby")
    assert not (await run('show "Alex and Sam waving" during "missing"')).get("nearby")
    await db.execute(t.tracks.update().where(t.tracks.c.id == later).values(label="Changed"))
    assert not (await run()).get("nearby")


@pytest.mark.parametrize("mode", ["fast", "accurate"])
@pytest.mark.parametrize("rerank", [True, False])
@pytest.mark.usefixtures("without_local_planner")
async def test_separate_observations_recover_top_action_for_review_only(
    search_catalog, named_tracks, monkeypatch, mode, rerank
):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from indexer.api.routes import agent, search, similar

    db, user, scope, _, videos, revisions = search_catalog
    await named_tracks(1, "face", "Sam", 220, 450)
    later = await named_tracks(1, "face", "Sam", 3350, 3990)
    await named_tracks(1, "face", "Alex Rivera", 1600, 2050)
    rows = await db.execute(
        select(t.fragments.c.id, t.fragments.c.start_ms)
        .join(t.tracks)
        .where(t.tracks.c.revision_id == revisions[1], t.tracks.c.kind == "face")
    )
    times = {200: [300], 220: [300], 1600: [1650, 1830], 3350: [3380, 3610]}
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=f,
                pts=ms,
                box={"tb": [1, 1000]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for f, begin in rows
            for ms in times[begin]
        ],
    )
    prompt = AsyncMock(return_value="scene")
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "question_vector", prompt)
    frames = [(300, 0.43), (2660, 0.87), (3380, 0.44), (3120, 0.94), (3770, 0.99)]
    monkeypatch.setattr(similar, "visual_batch", AsyncMock(return_value={revisions[1]: frames}))
    monkeypatch.setattr(agent.grounding, "available", lambda: False)
    monkeypatch.setattr(agent, "renew", AsyncMock())
    monkeypatch.setattr(agent, "hydrate", AsyncMock())

    async def run(query="Sam and Alex exchanging gifts while standing beside a tree"):
        return await search.search(
            search.Search(
                query=query,
                mode=mode,
                rerank=rerank,
                filters=search.Filters(video_ids=(videos[1],)),
            ),
            user,
            db,
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        )

    result = await run()
    prompt.assert_awaited_with("exchanging gifts while standing beside a tree")
    hits = result["retrieval" if mode == "fast" else "agent"]["items"]
    assert len(hits) == 1
    assert (hits[0]["matches"]["frame"]["at"] if mode == "fast" else hits[0]["frame_ms"]) == 300
    (hint,) = result["nearby"]
    assert hint["frame_ms"] == 3120
    assert hint["observations"] == [
        {"label": "Alex Rivera", "at": 1830},
        {"label": "Sam", "at": 3380},
    ]
    assert not {"shared_ms", "confidence", "explanation"}.intersection(hint)
    assert not result["answer"]
    assert not (await run('Sam and Alex waving when the captions read "missing"')).get("nearby")
    # A single visual spike, a lone label sample or a stale label is not enough.
    frames.remove((2660, 0.87))
    assert not (await run()).get("nearby")
    frames.append((2660, 0.87))
    await db.execute(
        t.detections.delete().where(
            t.detections.c.library_id == scope["library_id"], t.detections.c.pts == 3610
        )
    )
    assert not (await run()).get("nearby")
    await db.execute(t.tracks.update().where(t.tracks.c.id == later).values(label="Changed"))
    assert not (await run()).get("nearby")


async def test_pair_action_and_exact_caption_require_shared_time(
    search_catalog, named_tracks, subtitle_window, monkeypatch
):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from indexer.api.routes import agent, search, similar

    db, user, scope, _, videos, revisions = search_catalog
    await named_tracks(1, "face", "Sam", 700, 1500)
    fragments = await db.scalars(
        select(t.fragments.c.id)
        .join(t.tracks)
        .where(t.tracks.c.revision_id == revisions[1], t.tracks.c.kind == "face")
    )
    await db.execute(
        t.detections.insert(),
        [
            dict(
                **scope,
                id=uuid4(),
                fragment_id=f,
                pts=ms,
                box={"tb": [1, 1000]},
                score=0.9,
                status="observed",
                **{"class": "face"},
            )
            for f in fragments
            for ms in (700, 1050, 1200)
        ],
    )
    encoder = AsyncMock(return_value="visual")
    monkeypatch.setattr(similar, "enabled", lambda *args: True)
    monkeypatch.setattr(similar, "question_vector", encoder)
    monkeypatch.setattr(
        similar,
        "visual_batch",
        AsyncMock(return_value={revisions[1]: [(700, 0.98), (1050, 0.42), (1200, 0.99)]}),
    )
    monkeypatch.setattr(agent.grounding, "available", lambda: False)
    monkeypatch.setattr(agent, "hydrate", AsyncMock())
    monkeypatch.setattr(agent, "renew", AsyncMock())
    for mode in ("fast", "accurate"):
        for query in (
            'show "Alex and Sam waving" during "Three trains"',
            'Alex and Sam waving while the subtitles say "Three trains"',
            'Alex and Sam open gifts while standing by a tree when the captions read "Three trains"',
        ):
            for words in ("Three trains", "Other words"):
                body = search.Search(
                    query=query.replace("Three trains", words),
                    mode=mode,
                    filters=search.Filters(video_ids=(videos[1],)),
                )
                response = await search.search(
                    body,
                    user,
                    db,
                    request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
                )
                rows = response["agent" if mode == "accurate" else "retrieval"]["items"]
                assert len(rows) == int(words == "Three trains")
                if rows:
                    hit = rows[0]
                    assert (hit["start_ms"], hit["end_ms"]) == (1000, 1200)
                    if mode == "accurate":
                        assert hit["frame_ms"] == 1050 and "_paired_cue" not in hit
                    else:
                        assert hit["matches"]["frame"]["at"] == 1050
                        assert hit["cue_id"] == str(subtitle_window)
    assert {c.args[0] for c in encoder.await_args_list} == {
        "waving",
        "open gifts while standing by a tree",
    }


async def test_caption_constrained_pair_rechecks_the_exact_evidence(
    search_catalog, subtitle_window, monkeypatch
):
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from indexer.api.routes import agent

    db, user, _, generation, videos, revisions = search_catalog
    source = SimpleNamespace(revision_id=revisions[1])
    monkeypatch.setattr(agent, "reviewed", AsyncMock(return_value=source))
    monkeypatch.setattr(agent, "permitted", AsyncMock(return_value=True))
    hit = {
        "channel": "face",
        "video_id": videos[1],
        "start_ms": 1000,
        "end_ms": 1200,
        "_paired_cue": (subtitle_window, "Three trains"),
    }
    args = (db, user, generation, [hit], agent.Question(question="Fixture"))
    await agent.hydrate(*args)
    await agent.hydrate(*args, recheck=True)
    for edits in (
        {"_paired_version": 99},
        {"start_ms": 999},
        {"end_ms": 1351},
        {"_paired_cue": (subtitle_window, "Wrong words")},
    ):
        with pytest.raises(HTTPException) as exc:
            await agent.hydrate(db, user, generation, [hit | edits], args[-1], recheck=True)
        assert exc.value.status_code == 409


async def test_planned_action_uses_the_face_tick_before_speech_starts(
    search_catalog, named_tracks, monkeypatch
):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from indexer.api.routes import similar
    from indexer.providers.grounding import Grounder
    from indexer.search.nearby import Nearby

    db, user, scope, _, videos, revisions = search_catalog
    # The reviewed face spans 200–1200 ms. The same label's voice starts at 750 ms.
    fragment_id = await db.scalar(
        select(t.fragments.c.id)
        .join(t.tracks, t.fragments.c.track_id == t.tracks.c.id)
        .where(t.tracks.c.revision_id == revisions[1], t.tracks.c.label == "Alex Rivera")
    )
    await db.execute(
        t.detections.insert().values(
            **scope,
            id=uuid4(),
            fragment_id=fragment_id,
            pts=500 * 90,
            box={"tb": [1, 90000], "xyxy": [0.1, 0.2, 0.3, 0.4]},
            score=0.9,
            status="observed",
            **{"class": "face"},
        )
    )
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="scene"))
    monkeypatch.setattr(
        similar, "visual_batch", AsyncMock(return_value={revisions[1]: [(500, 0.91)]})
    )

    async def run(query, review):
        ids = (videos[1],)
        mentions = await similar.reviewed_mentions(db, user, query, ids)
        model = Grounder()
        monkeypatch.setattr(
            model, "predict", AsyncMock(side_effect=["both", "NONE", review, "backflipping", "yes"])
        )
        intent = await model.classify(mentions.text, named=True)
        subject = mentions.subject(intent)
        stages = []
        results = await similar.multimodal(
            similar.Related(query=query),
            user,
            db,
            video_ids=ids,
            subject=subject,
            capture=Nearby(intent, subject=subject, planned=True),
            progress=stages.append,
            use_reranker=False,
        )
        return results, stages

    action, stages = await run("alex rivera backflipping", "visual")
    (hit,) = action["items"]
    assert hit["matches"]["frame"]["at"] == 500
    assert set(hit["matches"]) == {"face", "frame"}
    assert action["person"]["required"] == ["face"]
    assert "voice" not in stages and action["person"]["channels"] == ["face"]

    mixed, stages = await run("alex rivera backflipping while speaking", "mixed")
    assert "voice" in stages and mixed["person"]["required"] == ["face", "voice"]
    assert not mixed["items"]


async def test_planner_resolves_voice_only_alias_without_borrowing_a_face(
    search_catalog, named_tracks, subtitle_window, monkeypatch
):
    from fastapi import HTTPException

    from indexer.api.routes import search, similar
    from indexer.providers.prompts.scene_v1 import Intent
    from indexer.search.nearby import Nearby

    db, user, _, _, videos, _ = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    await named_tracks(1, "voice", "Robin North", 720, 1150)
    query = "What did Robin North discuss about trains?"
    mentions = await similar.reviewed_mentions(db, user, query, ())
    assert mentions.text == "What did PERSON_1 discuss about trains"
    assert not (await similar.reviewed_mentions(db, user, query, (videos[2],))).names
    assert not (
        await similar.reviewed_mentions(db, dict(user, principal_id=uuid4()), query, ())
    ).names

    async def lookup(role, topic=""):
        decision = Intent(kind="other", role=role, speech=topic)
        ctx = Nearby(decision, subject=mentions.subject(decision), planned=True)
        body = search.Search(query=query)
        result = await search._search(body, user, db, capture=ctx)
        assert not result["items"]
        return result["retrieval"]["items"]

    (hit,) = await lookup("voice", "trains")
    assert hit["excerpt"] == "Three trains"
    assert (hit["start_ms"], hit["end_ms"]) == (1000, 1150)
    assert not await lookup("face")
    assert not await lookup("both")
    (turn,) = await lookup("voice")
    assert set(turn["matches"]) == {"voice"}
    await named_tracks(2, "face", "Robin South", 500, 1200)
    with pytest.raises(HTTPException, match="full reviewed"):
        await similar.reviewed_mentions(db, user, "Robin", ())


@pytest.mark.parametrize("role, expected", [("voice", (1000, 1150)), ("both", (1050, 1150))])
async def test_ask_keeps_a_named_speech_topic_bound_to_current_tracks(
    search_catalog, named_tracks, subtitle_window, monkeypatch, role, expected
):
    from unittest.mock import AsyncMock

    from indexer.api.routes import agent, similar
    from indexer.providers.prompts.scene_v1 import Intent
    from indexer.search.nearby import Nearby

    db, user, _, _, videos, revisions = search_catalog
    await named_tracks(1, "voice", "Robin North", 720, 1150)
    await named_tracks(1, "face", "Robin North", 1050, 1400)
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    query = "Robin North discussing trains" + (" on camera" if role == "both" else "")
    mentions = await similar.reviewed_mentions(db, user, query, (videos[1],))
    intent = Intent(kind="other", role=role, speech="trains")
    context = Nearby(intent, subject=mentions.subject(intent), planned=True)
    question = agent.PlannedQuestion(question=query, video_id=videos[1], capture=context)
    source = SimpleNamespace(revision_id=revisions[1])
    monkeypatch.setattr(agent, "reviewed", AsyncMock(return_value=source))
    monkeypatch.setattr(agent, "renew", AsyncMock())
    result = await agent.run_agent(question, None, user, db, None)
    assert result["strategy"] == "track"
    (hit,) = result["items"]
    assert (hit["start_ms"], hit["end_ms"]) == expected
    assert hit["_paired_cue"] == (subtitle_window, "Three trains")
    assert {kind for kind, _ in hit["_supports"]} == context.subject.required


@pytest.mark.parametrize("channel", ["sound", "ocr"])
async def test_planned_event_without_measurement_never_returns_a_caption(
    search_catalog, named_tracks, subtitle_window, monkeypatch, channel
):
    from unittest.mock import AsyncMock

    from indexer.api.routes import agent, search, similar
    from indexer.providers.prompts.scene_v1 import Intent
    from indexer.search import explain
    from indexer.search.agent import interpreted_plan
    from indexer.search.nearby import Nearby

    db, user, _, generation, videos, _ = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    query = "Three trains"
    intent = Intent(kind="other", **{"sound" if channel == "sound" else "screen": query})
    words = AsyncMock(
        return_value={
            "items": [
                {
                    "id": subtitle_window,
                    "video_id": videos[1],
                    "title": "Recording",
                    "start_ms": 1000,
                    "end_ms": 1350,
                    "excerpt": query,
                    "explanation": explain.direct("terms"),
                }
            ],
            "state": "complete",
        }
    )
    monkeypatch.setattr(agent, "transcript_matches", words)
    context = Nearby(intent, planned=True)
    fast = search.Search(query=query, filters=search.Filters(video_ids=(videos[1],)))
    result = await search._search(fast, user, db, capture=context)
    assert not result["items"] and not result["retrieval"]["items"]
    body = agent.SearchQuestion(
        question=query,
        video_id=videos[1],
        language=None,
        subject=None,
        capture=context,
        progress=lambda stage: None,
        rerank=True,
        limit=10,
    )
    action = interpreted_plan(query, intent)
    hits, _ = await agent.retrieve(db, user, body, action, action.query, generation)
    words.assert_not_awaited()
    assert not hits


async def test_explicit_speaker_words_exclude_overlapping_turns(
    search_catalog, named_tracks, subtitle_window
):
    from sqlalchemy import select

    db, user, scope, _, videos, _ = search_catalog
    track = await named_tracks(1, "voice", "Dana", 950, 1550)
    fragment_id = await db.scalar(select(t.fragments.c.id).where(t.fragments.c.track_id == track))
    params = {"video_ids": (videos[1],), "track_id": track}
    assert (await matches(db, user, "voice", words="trains", **params))["items"]
    await db.execute(
        t.turns.insert().values(
            **scope, fragment_id=fragment_id, language="en", overlap_group=uuid4()
        )
    )
    assert (await matches(db, user, "voice", **params))["items"]
    assert not (await matches(db, user, "voice", words="trains", **params))["items"]


async def test_track_named_search_uses_whole_reviewed_labels(search_catalog, named_tracks):
    from indexer.api.routes import search

    db, user, _, _, videos, _ = search_catalog
    await named_tracks(1, "voice", "Dana", 0, 200)
    await named_tracks(1, "voice", "Danah", 300, 400)
    await named_tracks(1, "voice", "Dana", 500, 600, reviewed=False)
    result = await search.search(
        search.Search(query="voice named Dana", filters=search.Filters(video_ids=(videos[1],))),
        user,
        db,
    )
    assert [(h["label"], h["start_ms"]) for h in result["tracks"]["items"]] == [("Dana", 0)]


async def test_model_sound_span_does_not_match_a_different_event_in_the_request(
    search_catalog, named_tracks, monkeypatch
):
    from indexer.api.routes import similar
    from indexer.providers.prompts.scene_v1 import Intent
    from indexer.search.nearby import Nearby

    db, user, _, _, videos, _ = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    await named_tracks(1, "sound", "Thunder", 100, 500, reviewed=False)
    await named_tracks(1, "sound", "Rain", 900, 1100, reviewed=False)
    result = await similar.multimodal(
        similar.Related(query="hear rain in the thunder recording"),
        user,
        db,
        video_ids=(videos[1],),
        capture=Nearby(Intent(kind="other", sound="rain"), planned=True),
    )
    assert [row["matches"]["sound"]["text"] for row in result["items"]] == ["Rain"]


async def test_fast_search_binds_only_authorized_reviewed_names(
    search_catalog, named_tracks, subtitle_window, monkeypatch
):
    from indexer.api.routes import search, similar

    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    db, user, _scope, _generation, videos, _revisions = search_catalog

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
    # The face stops at 1200. The caption and the requested voice continue.
    assert (hit["start_ms"], hit["end_ms"], hit["excerpt"]) == (1000, 1350, "Three trains")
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


async def test_joint_batch_joins_require_same_revision_and_positive_overlap(
    search_catalog, subtitle_window
):
    from sqlalchemy import select

    from indexer.api.routes import compound

    db, user, scope, generation, _, revisions = search_catalog
    f, k = t.fragments.c, t.tracks.c
    groups = tuple(revisions[:3])
    fragments = (
        await db.execute(
            select(f.id, k.revision_id, k.kind)
            .join(t.tracks)
            .where(k.revision_id.in_(groups), k.kind.in_(("face", "voice")))
        )
    ).all()
    for row in fragments:
        if row.kind == "voice":
            await db.execute(t.turns.insert().values(**scope, fragment_id=row.id, language="en"))
        if row.revision_id != revisions[1]:
            await db.execute(
                t.fragments.update().where(f.id == row.id).values(start_ms=1000, end_ms=1300)
            )
    plan = SimpleNamespace(voice="Alex Rivera", face="Alex Rivera", topic="trains")
    found = await compound.aligned(db, user, groups, generation, plan, "en")
    assert list(found) == [revisions[1]]
    assert [(s.start_ms, s.end_ms, s.id) for s in found[revisions[1]]] == [
        (1000, 1200, subtitle_window)
    ]
    await db.execute(
        t.fragments.update()
        .where(
            f.id.in_(
                [
                    row.id
                    for row in fragments
                    if row.kind == "face" and row.revision_id == revisions[1]
                ]
            )
        )
        .values(end_ms=1000)
    )
    assert not await compound.aligned(db, user, groups, generation, plan, "en")
