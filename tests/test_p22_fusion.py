from types import SimpleNamespace

import pytest

from indexer.search import explain
from indexer.search.fuse import rrf, score, top
from indexer.search.moments import combine


@pytest.mark.parametrize("kind", ["silent", "caption", "paired", "named"])
def test_repeated_visual_peaks_survive_a_single_long_interval(kind):
    from indexer.search.people import parse

    frames = [
        (100, 0.33),
        (240, 0.329),
        (500, 0.08),
        (800, 0.32),
        (1000, 0.319),
        (1400, -0.1),
        (1700, 0.31),
        (1800, 0.309),
    ]
    cue = {"video_id": "v", "id": 1, "start_ms": 0, "end_ms": 2000, "score": 1, "excerpt": "text"}
    event = dict(cue, kind="face", fragment_id="f", label="Alex")
    rows = combine(
        [("v", "Film", 2000, [], frames, [])],
        literal=[cue] if kind in ("caption", "paired") else [],
        require_overlap=kind == "paired",
        person=parse("Alex waving") if kind == "named" else None,
        events=[event] if kind == "named" else [],
    )
    assert [r["matches"]["frame"]["at"] for r in rows] == [100, 800, 1700]
    assert len({r["id"] for r in rows}) == 3
    if kind == "caption":
        assert [r["cue_id"] for r in rows] == ["1", None, None]
    if kind == "paired":
        assert all(r["cue_id"] == "1" and r["alignment"] == "overlap" for r in rows)
    if kind == "named":
        assert all(r["start_ms"] <= r["matches"]["frame"]["at"] < r["end_ms"] for r in rows)


def test_no_extra_peaks_on_plateaus_or_small_fluctuations():
    frames = [(i * 100, 0.23 + (i % 3) / 1000) for i in range(30)]
    assert len(combine([("v", "Film", 3000, [], frames, [])])) == 1


def test_confidence_precedes_channel_rank_and_source_diversity_at_the_cutoff():
    cue = SimpleNamespace(start_ms=0, end_ms=500, text="related")
    sources = [
        ("related", "A", 8000, [cue], [(100, 0.9)], [(0, 0.9)]),
        ("silent", "B", 8000, [], [(1000, 0.95)], []),
        ("terms", "C", 8000, [], [], []),
        ("weak", "D", 8000, [], [(500, -0.3)], []),
    ]
    literal = [
        {"video_id": "terms", "start_ms": ms, "end_ms": ms + 400, "score": 1}
        for ms in (1000, 2000, 3000)
    ]
    for size in range(1, 7):
        hits = combine(sources, limit=size, literal=literal)
        levels = [explain.combined(h)["confidence"] for h in hits]
        assert levels == [2, 2, 2, 1, 1][:size]
        assert len({h["id"] for h in hits}) == min(5, size)
        assert all(hit["video_id"] != "weak" for hit in hits)
        assert [h["start_ms"] for h in hits[:3]] == [1000, 2000, 3000][:size]


def test_unsupported_frames_do_not_fill_the_page_or_bypass_fusion():
    from indexer.api.routes.similar import explained_frames

    sources = [("silent", "Film", 16000, [], [(0, 0.0), (12200, -0.3)], [])]
    assert combine(sources) == []
    frames = [{"score": score, "start_ms": ms} for ms, score in sources[0][4]]
    assert explained_frames(frames) == []
    cue = {"video_id": "silent", "start_ms": 0, "end_ms": 1000, "score": 1.0}
    assert not combine(sources, literal=[cue], require_overlap=True)
    (valid,) = combine(sources, literal=[cue])
    assert valid["matches"]["keyword"]["score"] == 1


def test_joint_query_preserves_long_tail_and_separates_visual_facets():
    from indexer.search.compound import parse, selector, topic_matches

    text = (
        "fetch me the segment where Domesh is speaking about hitting a strike and "
        "Prakash wearing a black hoodie and Lenskart glasses with green pant hits a strike in Bruneswick stadium"
    )
    plan = parse(text)
    assert len(text) > 160
    assert (plan.voice, plan.face, plan.topic) == ("Domesh", "Prakash", "hitting a strike")
    assert plan.needs_motion()
    assert not parse("when River says railway and Atlas is wearing blue").needs_motion()
    assert not parse("River says railway and Atlas appears in a cartoon").needs_motion()
    assert plan.descriptions() == [
        ("appearance", "wearing a black hoodie and Lenskart glasses with green pant"),
        ("action", "hits a strike"),
        ("place", "Bruneswick stadium"),
    ]
    assert topic_matches(plan.topic, "He hit a strike!")
    assert not topic_matches(plan.topic, "The stadium is full.")
    assert not topic_matches('"hit a strike"', "hitting a strike")
    assert parse('"' + text + '"') is None
    assert parse("voice 1 with station") is None
    assert parse("when River says railway and Atlas is wearing blue").face == "Atlas"
    assert selector("speaker ID 3", "voice") == 3
    with pytest.raises(ValueError):
        selector("speaker ID 3", "face")
    with pytest.raises(ValueError):
        parse(text.replace("wearing", "not wearing"))


def test_joint_ranking_requires_positive_clauses_and_clips_to_intersection():
    from indexer.api.routes.compound import ranked

    source = SimpleNamespace(video_id="video", title="Sample")
    span = SimpleNamespace(
        id="cue",
        version=0,
        appearance="f",
        turn="v",
        face="Atlas",
        voice="River",
        excerpt="railway",
        start_ms=50,
        end_ms=3000,
    )
    items = ranked(
        [(source, 1000, span, [0.2, 0.35]), (source, 2000, span, [0.7, -0.02])],
        [("appearance", "wearing blue"), ("action", "running")],
        5,
    )
    assert len(items) == 1
    item = items[0]
    assert (item["start_ms"], item["frame_ms"], item["end_ms"]) == (50, 1000, 3000)
    assert item["explanation"]["confidence"] == 1
    assert item["rank_score"] == pytest.approx(2 / 61)
    assert item["matches"]["voice"]["text"] == "River"


def test_joint_ranking_preserves_repeated_actions_and_overlapping_distinct_cues():
    from indexer.api.routes.compound import ranked

    source = SimpleNamespace(video_id="video", title="Sample")
    span = SimpleNamespace(
        id="one",
        version=1,
        appearance="a",
        turn="v",
        face="A",
        voice="B",
        excerpt="topic",
        start_ms=0,
        end_ms=2700,
    )
    other = SimpleNamespace(**{**vars(span), "id": "two", "start_ms": 2400, "end_ms": 3500})
    rows = [
        (source, 100, span, [0.32]),
        (source, 200, span, [0.31]),
        (source, 400, span, [-0.05]),
        (source, 900, span, [0.30]),
        (source, 2600, other, [0.29]),
    ]
    result = ranked(rows, [("action", "waving")], 10)
    assert [h["frame_ms"] for h in result] == [100, 900, 2600]


async def test_frame_only_request_skips_caption_projection(monkeypatch, search_catalog):
    from indexer.api.routes import search, similar

    db, user, _, _, videos, _ = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda *_: False)
    monkeypatch.setattr(search, "latest_edits", lambda _: pytest.fail("read excluded captions"))
    result = await search.search(
        search.Search(
            query="lantern", filters=search.Filters(video_ids=(videos[0],), channels=("frame",))
        ),
        user,
        db,
    )
    assert not result["items"] and result["retrieval"]["missing"] == ["visual"]


async def test_joint_filters_before_fetching_vectors():
    from uuid import uuid4

    import numpy as np

    from indexer.api.routes.compound import score_frames

    class DB:
        calls = 0

        async def execute(self, sql):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    all=lambda: [(0, [0, 500]), (1, [1000, 1500]), (2, [2000, 2500])]
                )
            assert [1] in sql.compile().params.values()
            return [
                SimpleNamespace(
                    ordinal=1,
                    times_ms=[1000, 1500],
                    embeddings=np.eye(2, 768, dtype="<f4").tobytes(),
                )
            ]

    db = DB()
    span = SimpleNamespace(start_ms=1000, end_ms=1500)
    scores, count = await score_frames(
        db,
        {"library_id": uuid4(), "tenant_id": uuid4()},
        SimpleNamespace(id=uuid4()),
        [span],
        np.eye(2, 768),
    )
    assert count == 6 and scores == [(1000, span, [1, 0])]


def test_audit():
    assert score({"asr": 0.9, "image": 0.7}, {"asr": 1, "image": 1, "ocr": 1}) == pytest.approx(
        8 / 15
    )
    assert top(((str(i), i) for i in range(101)), 1) == [("100", 100)]
    assert top([("B", 1), ("A", 1)], 1) == [("A", 1)]
    assert rrf({"asr": ["a", "b"], "ocr": ["b"]})[0][0] == "b"


def test_caption_boundary_and_source_isolation():
    cues = [SimpleNamespace(start_ms=30000, end_ms=31600, text="காலை")]
    results = combine(
        [
            ("older", "A", 60000, cues, [(31599, 0.75), (31600, 0.8)], [(30000, 0.76)]),
            ("newer", "B", 60000, [], [(31599, 0.82)], []),
        ]
    )
    assert len(results) == 3
    assert (results[0]["video_id"], results[0]["end_ms"]) == ("older", 31600)
    assert results[0]["matches"]["frame"]["at"] == 31599
    assert results[0]["excerpt"] == "காலை"
    assert all(hit["excerpt"] is None for hit in results[1:])
    for hit in results[1:]:
        sample = hit["matches"]["frame"]["at"]
        assert hit["start_ms"] == hit["match_end_ms"] == sample
        assert hit["clip_start_ms"] == sample - 2000
        assert hit["end_ms"] == sample + 4000


def test_three_rankings_preserve_channel_times_and_keyword_scope():
    cue = SimpleNamespace(start_ms=3200, end_ms=5800, text="Blue lantern")
    results = combine(
        [
            ("a", "A", 8000, [cue], [(4000, 0.3)], [(3200, 0.6)]),
            ("b", "B", 8000, [], [(5000, 0.35)], []),
        ],
        literal=[{"video_id": "a", "start_ms": 3200, "score": 1}],
    )
    assert results[0]["video_id"] == "a"
    assert results[0]["matches"]["keyword"]["at"] == 3200
    assert results[0]["matches"]["frame"]["at"] == 4000
    assert results[1]["matches"].keys() == {"frame"}


@pytest.mark.parametrize(
    "query, expected, shortened",
    [
        ('"a blue umbrella"', "a blue umbrella", False),
        ('When was "train" mentioned?', "train", False),
        ("what is on the table?", "what is on the table?", False),
        ("x" * 190, "x" * 190, False),
        ("x" * 421, "x" * 421, False),
    ],
)
async def test_all_media_includes_visual_candidates_without_claims(
    monkeypatch, query, expected, shortened
):
    from indexer.api.routes import search, similar, tracks

    calls = []

    async def transcript(*args, all_terms=False):
        return {"items": [], "citations": [], "state": "complete", "answer": None}

    async def ranked(body, *args, **kwargs):
        calls.append((kwargs["visual_prompt"] or body.query, kwargs["channels"]))
        return {"items": [], "visual": {"items": [], "frame_count": 8}, "missing": []}

    async def overlap(*args, include_visual):
        assert include_visual == ('"' not in query)

    monkeypatch.setattr(search, "transcript_matches", transcript)
    monkeypatch.setattr(similar, "multimodal", ranked)
    monkeypatch.setattr(tracks, "overlap_clips", overlap)
    result = await search.search(search.Search(query=query), {}, None)
    assert result["retrieval"]["query_shortened"] is shortened
    assert result["citations"] == [] and result["answer"] is None
    assert calls == [(expected, ("frame",) if '"' in query else ())]
    text = search.Search(query=query, filters=search.Filters(channels=("subtitle",)))
    assert "retrieval" not in await search.search(text, {}, None)
    assert len(calls) == 1


def test_complex_person_request_retains_actions_and_multiple_peaks_inside_speech():
    from indexer.search.people import parse

    subject = parse("River wearing a red coat and holding a sign while talking about trains")
    assert subject.visual == "wearing a red coat and holding a sign"
    assert subject.topic == "trains"
    events = [
        {
            "video_id": "v",
            "kind": kind,
            "label": "River",
            "fragment_id": kind,
            "start_ms": 0,
            "end_ms": end,
        }
        for kind, end in (("voice", 11500), ("face", 12000))
    ]
    cue = SimpleNamespace(id=1, start_ms=2000, end_ms=11000, text="late trains")
    source = (
        "v",
        "Example",
        12000,
        [cue],
        [(900, 1.0), (2500, 0.76), (2650, 0.73), (7400, 0.95), (11000, 1.0)],
        [],
    )
    hits = combine([source], person=subject, events=events)
    assert [h["matches"]["frame"]["at"] for h in hits] == [7400, 2500]
    assert len({h["id"] for h in hits}) == 2
    for h in hits:
        assert {"frame", "voice", "face", "keyword"} == h["matches"].keys()
        assert 2000 <= h["start_ms"] <= h["matches"]["frame"]["at"] < h["end_ms"] <= 11000


@pytest.mark.parametrize("quoted", [True, False])
async def test_long_visual_search_preserves_late_conditions(search_catalog, monkeypatch, quoted):
    from unittest.mock import AsyncMock

    from indexer.api.routes import search, similar
    from indexer.search.agent import plan

    db, user, _, _, videos, _ = search_catalog
    scene = (
        "a cyclist wearing a yellow jacket holding a blue bag near a bench "
        "outside the station with a crowd of people watching the street "
        "as rain starts falling while a red bus pulls away"
    )
    assert 160 < len(scene) < 420
    query = f'show "{scene}" during "morning train"' if quoted else scene
    if quoted:
        assert plan(query, "all").query == scene
        monkeypatch.setattr(
            search,
            "transcript_matches",
            AsyncMock(
                return_value={
                    "items": [
                        {
                            "id": "cue",
                            "video_id": videos[0],
                            "start_ms": 0,
                            "end_ms": 100,
                            "score": 1,
                        }
                    ],
                    "citations": [],
                    "state": "complete",
                    "coverage": {},
                }
            ),
        )
    encoder = AsyncMock(return_value="scene")
    monkeypatch.setattr(similar, "question_vector", encoder)
    monkeypatch.setattr(similar, "enabled", lambda *a: True)
    monkeypatch.setattr(similar, "visual_batch", AsyncMock(return_value={}))
    channels = ("frame", "subtitle") if quoted else ("frame",)
    result = await search.search(
        search.Search(
            query=query, filters=search.Filters(channels=channels, video_ids=(videos[0],))
        ),
        user,
        db,
    )
    encoder.assert_awaited_once_with(scene)
    assert not result["retrieval"]["query_shortened"]


def test_visual_peaks_use_distance_instead_of_fixed_clock_buckets():
    from indexer.api.routes.similar import frame_candidates

    frames = [(9800, 0.99), (10100, 0.98), (4100, 0.85), (2600, 0.7)]
    hits = combine([("v", "Video", 14000, [], frames, [])])
    assert [h["matches"]["frame"]["at"] for h in hits] == [9800, 4100]
    longer = [(i * 5000, 0.9 - i / 100) for i in range(30)]
    rows = list(frame_candidates("v", "Video", 150000, longer))
    assert [r["start_ms"] for r in rows] == [at for at, _ in longer[:24]]


async def test_accurate_visual_constraint_considers_late_caption_before_limiting(monkeypatch):
    from uuid import uuid4

    from indexer.api.routes import agent
    from indexer.search.agent import Plan

    late = uuid4()

    async def transcript(body, user, db, lookup):
        assert lookup.text == "platform 2" and lookup.visual == "a cyclist with a green bag"
        return {
            "items": [
                {
                    "id": late,
                    "excerpt": lookup.text,
                    "video_id": "v",
                    "title": "Example",
                    "start_ms": 91000,
                    "end_ms": 92100,
                    "explanation": {},
                }
            ],
            "state": "complete",
        }

    async def ranked(body, user, db, **kwargs):
        assert kwargs["require_overlap"]
        return {
            "items": [
                dict(kwargs["literal"][0], cue_id=str(late), matches={"frame": {"at": 91500}})
            ],
            "missing": [],
            "visual": None,
        }

    monkeypatch.setattr(agent, "transcript_matches", transcript)
    monkeypatch.setattr(agent, "multimodal", ranked)
    prompt = "a cyclist with a green bag"
    action = Plan(tool="paired", query=prompt, phrase="platform 2")
    hits, missing = await agent.retrieve(
        None, {}, agent.Question(question=prompt), action, prompt, None
    )
    assert not missing and [(h["frame_ms"], h["cue_id"]) for h in hits] == [(91500, late)]


def test_temporal_fusion_respects_gaps_and_exact_ends():
    cues = [
        SimpleNamespace(start_ms=900, end_ms=1400, text="Hello"),
        SimpleNamespace(start_ms=1450, end_ms=2000, text="Next"),
    ]
    hits = [(24000, 0.95), (1400, 0.85), (1300, 0.41), (1700, 0.37)]
    combined = combine(
        [("v", "Example", 28000, cues, hits, [(900, 0.78), (1450, 0.31)])],
        literal=[{"video_id": "v", "start_ms": 900, "end_ms": 1400, "score": 1}],
    )
    assert combined[0]["matches"]["frame"]["at"] == 1300
    assert combined[0]["excerpt"] == "Hello"
    assert combined[0]["alignment"] == "overlap"
    assert next(x for x in combined if x["excerpt"] == "Next")["matches"]["frame"]["at"] == 1700
    for x in combined:
        if x["matches"]["frame"]["at"] in (1400, 24000):
            assert not x["excerpt"] and x["alignment"] == "single"


def test_simultaneous_captions_keep_independent_ids():
    cues = [SimpleNamespace(id=i, start_ms=1000, end_ms=2000, text=str(i)) for i in (1, 2)]
    hits = combine(
        [("v", "Title", 4000, cues, [(1200, 0.8)], [(1000, 0.8, 1), (1000, 0.7, 2)])],
        literal=[{"id": 2, "video_id": "v", "start_ms": 1000, "end_ms": 2000, "score": 1}],
    )
    assert [x["excerpt"] for x in hits] == ["2", "1"]
    assert "keyword" not in hits[1]["matches"]


def test_batched_scores_validate_each_vector_and_skip_stale_versions():
    import numpy as np

    from indexer.api.routes.similar import text_scores

    cues = [SimpleNamespace(id=i, version=1, start_ms=i * 1000) for i in range(266)]
    arr = np.eye(1, 1024, dtype="<f4")[0]
    vec = {(i, 1): arr.tobytes() for i in range(265)}
    vec[265, 0] = arr.tobytes()
    assert list(text_scores(cues, vec, arr)) == [(i * 1000, 1.0, i) for i in range(265)]
    vec[2, 1] = vec[2, 1][:-4]
    vec[3, 1] += b"0000"
    with pytest.raises(ValueError):
        list(text_scores(cues, vec, arr))


async def test_visual_constraint_ranks_only_exact_caption_overlaps(monkeypatch):
    from fastapi import HTTPException

    from indexer.api.routes import search, similar, tracks
    from indexer.search.parse import parse_subtitles

    body = search.Search(query='show "blue train" during "Hello"')
    parsed = parse_subtitles(body.query)
    assert parsed.text == "Hello" and parsed.visual == "blue train"
    with pytest.raises(ValueError):
        parse_subtitles('show "blue train" during ""')
    hits = [
        {
            "start_ms": i * 1000,
            "end_ms": i * 1000 + 500,
            "id": i,
            "score": 1,
            "video_id": "v",
            "excerpt": "Hello",
        }
        for i in (1, 2, 3)
    ]

    async def transcript(*args, all_terms=False):
        return {
            "items": hits,
            "citations": [{"id": x["id"]} for x in hits],
            "coverage": {},
            "state": "complete",
        }

    async def ranked(query, *args, **kwargs):
        assert query.query == "blue train" and kwargs["require_overlap"]
        sources = [("v", "Title", 9000, [], [(1100, 0.1), (2100, 0.8), (3500, 0.99)], [])]
        return {
            "items": combine(sources, literal=kwargs["literal"], require_overlap=True),
            "visual": None,
            "missing": [],
        }

    async def overlap(db, user, result, language, **kwargs):
        assert [x["id"] for x in result["items"]] == [2, 1]

    monkeypatch.setattr(search, "transcript_matches", transcript)
    monkeypatch.setattr(similar, "multimodal", ranked)
    monkeypatch.setattr(tracks, "overlap_clips", overlap)
    result = await search.search(body, {}, None)
    assert [x["id"] for x in result["citations"]] == [2, 1]
    assert result["retrieval"]["constrained"]
    with pytest.raises(HTTPException):
        await search.search(
            search.Search(query=body.query, filters=search.Filters(channels=("subtitle",))),
            {},
            None,
        )


def test_dense_caption_library_cannot_crowd_out_top_silent_video():
    cues = [
        SimpleNamespace(start_ms=1000 * i, end_ms=1000 * i + 500, text="other") for i in range(60)
    ]
    other = [(c.start_ms, 0.1) for c in cues]
    hits = combine(
        [
            ("talk", "Meeting", 60000, cues, other, other),
            ("silent", "Blue", 8000, [], [(0, 0.15), (4000, 0.92)], []),
        ],
        limit=8,
    )
    assert len(hits) == 8
    assert any(h["video_id"] == "silent" and h["matches"]["frame"]["at"] == 4000 for h in hits[:3])
    assert len({h["id"] for h in hits}) == 8


def test_near_identical_blue_frames_keep_leading_silent_candidate():
    cues = [
        SimpleNamespace(start_ms=1000 * i, end_ms=1000 * i + 900, text="meeting") for i in range(36)
    ]
    scores = [(c.start_ms, 0.162101) for c in cues]
    library = [("silent", "Video", 8000, [], [(4000, 0.1621001)], [])]
    library.extend(
        (str(i), "Talk", 38000, cues, [*scores, (37000, 0.162102)], scores) for i in range(12)
    )
    results = combine(library, limit=20)
    assert any(r["video_id"] == "silent" for r in results[:5])


def test_joint_track_ranking_requires_a_common_instant_and_current_recording():
    def hit(kind, a, b, i):
        return {
            "kind": kind,
            "video_id": "a",
            "start_ms": a,
            "end_ms": b,
            "fragment_id": str(i),
            "confidence": 0.88,
            "label": "clock",
        }

    events = [
        hit("sound", 0, 3000, 0),
        hit("object", 1000, 1500, 1),
        hit("voice", 900, 1200, 2),
        hit("face", 2000, 3000, 3),
        hit("mask", 500, 1000, 4),
    ]
    rows = combine(
        [
            (
                "a",
                "video",
                4000,
                [SimpleNamespace(start_ms=500, end_ms=2800, text="clock")],
                [(1000, 0.75)],
                [(500, 0.55)],
            ),
            ("b", "different video", 4000, [], [(1000, 0.89)], []),
        ],
        events=events,
    )
    assert rows[0]["matches"].keys() == {"object", "sound", "voice", "frame", "transcript"}
    assert all(v["rank"] for v in rows[0]["matches"].values())
    assert all(row["matches"].keys() == {"frame"} for row in rows if row["video_id"] == "b")
    assert len([r for r in rows if "face" in r["matches"]]) == 1
    assert len([r for r in rows if "mask" in r["matches"]]) == 1
    assert not any("object" in r["matches"] and "mask" in r["matches"] for r in rows)
    assert not combine(
        [("a", "video", 4000, [], [(1000, 0.95)], [])], events=events, require_overlap=True
    )


@pytest.mark.parametrize("step", [0, 2])
def test_isolated_events_do_not_rescan_the_remaining_channel(step):
    from indexer.search.moments import supported

    reads = 0

    class Event(dict):
        def __getitem__(self, key):
            nonlocal reads
            reads += key == "start_ms"
            return super().__getitem__(key)

    events = [
        Event(kind="voice", start_ms=i * step, end_ms=i * step + 2, label="A", fragment_id=i)
        for i in range(256)
    ]
    assert len(list(supported([], events, []))) == len(events)
    # Count work, independent of hardware, for both tied and disjoint intervals.
    assert reads < 20 * len(events)


def test_isolated_events_preserve_first_eligible_per_channel_and_shared_frame():
    from indexer.search.moments import supported

    def event(kind, start, end, key, label):
        return {
            "kind": kind,
            "start_ms": start,
            "end_ms": end,
            "fragment_id": key,
            "label": label,
            "confidence": 0.7,
        }

    events = [
        event("voice", 0, 100, "v", "long"),
        event("object", 4, 6, "b", "next"),
        event("object", 7, 8, "a", "later"),
        event("sound", 9, 12, "s", "new"),
        event("object", 4, 6, "a", "first"),
        event("object", 4, 6, "a", "duplicate"),
        event("sound", 5, 9, "t", "short"),
        event("mask", 6, 7, "m", "touching"),
    ]
    rows = list(supported([], events, [(4, 0.9), (5, 0.8), (6, 1.0)]))
    assert [[hit.get("text", hit["at"]) for hit in row[-1].values()] for row in rows] == [
        ["first", "short", "long", 5],
        ["duplicate", 4],
        ["next", 4],
        ["touching", 6],
        ["later"],
        ["new"],
    ]


def test_audio_only_and_silent_object_fusion_does_not_require_captions():
    hit = {
        "kind": "sound",
        "video_id": "s",
        "start_ms": 0,
        "end_ms": 2200,
        "fragment_id": "s1",
        "confidence": 0.81,
        "label": "Music",
    }
    other = dict(hit, kind="object", fragment_id="o1", label="clock")
    result = combine([("s", "test", 5000, [], [], [])], events=[hit, other])
    assert len(result) == 1
    assert result[0]["matches"]["sound"]["text"] == "Music"
    assert result[0]["matches"]["object"]["text"] == "clock"
    assert result[0]["rank_score"] == pytest.approx(2 / 61)
    assert combine([("s", "test", 5000, [], [], [])], events=[hit])[0]["excerpt"] is None


def test_detector_terms_are_whole_classes_not_substrings():
    from indexer.api.routes.similar import label_terms

    tokens = label_terms("Find a Traffic Light over the carpet")
    assert "traffic light" in tokens and "car" not in tokens


def test_matching_name_is_a_label_vote_not_a_voice_identity_claim():
    from indexer.search.explain import combined

    event = {
        "kind": "voice",
        "video_id": "s",
        "start_ms": 0,
        "end_ms": 2300,
        "fragment_id": "v",
        "confidence": 0,
        "label": "Atlas",
    }
    clip = combine([("s", "test", 5000, [], [], [])], events=[event])[0]
    info = combined(clip)
    assert info["reason"] == "event" and info["confidence"] < 3
    assert info["votes"] == [{"source": "voice", "rank": 1}]


async def test_progressive_search_reuses_one_read_and_cancels_cleanly(monkeypatch):
    import asyncio
    import json

    from indexer.api.routes import search, similar

    ready, stop = asyncio.Event(), asyncio.Event()
    calls = []

    async def transcript(*args, all_terms=False):
        calls.append(1)
        return {
            "items": [
                {
                    "id": "a",
                    "video_id": "v",
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "title": "Test",
                    "excerpt": "line\nevent: result",
                }
            ],
            "citations": [],
            "answer": None,
            "state": "complete",
        }

    async def ranked(*args, **kwargs):
        try:
            await ready.wait()
            return {"items": [], "visual": None, "missing": []}
        finally:
            stop.set()

    monkeypatch.setattr(search, "transcript_matches", transcript)
    monkeypatch.setattr(similar, "multimodal", ranked)
    body = search.Search(query='"lantern"', filters=search.Filters(channels=("frame", "subtitle")))
    from unittest.mock import AsyncMock

    db = AsyncMock()
    response = await search.search(body, {}, db, "text/event-stream")
    stream = response.body_iterator
    first = await asyncio.wait_for(anext(stream), 2)
    assert first.startswith("event: progress\n")
    data = json.loads(first.split("data: ", 1)[1])
    assert data == {"stage": "subtitles", "elapsed_ms": data["elapsed_ms"]}
    assert data["elapsed_ms"] >= 0
    part = await asyncio.wait_for(anext(stream), 2)
    assert part.startswith("event: captions\n") and part.count("event: result\n") == 0
    assert json.loads(part.split("data: ", 1)[1])["items"][0]["id"] == "a"
    ready.set()
    final = [chunk async for chunk in stream]
    assert len(final) == 1 and final[0].startswith("event: result\n")
    assert len(calls) == 1
    db.rollback.assert_awaited_once()
    ready.clear()
    stop.clear()
    db = AsyncMock()
    response = await search.search(body, {}, db, "text/event-stream")
    stream = response.body_iterator
    await anext(stream)
    await stream.aclose()
    assert stop.is_set()
    db.rollback.assert_awaited_once()


async def test_stream_does_not_publish_unchecked_combined_hits_or_raw_errors(monkeypatch):
    from fastapi import HTTPException

    from indexer.api.routes import search, similar

    async def transcript(*args, all_terms=False):
        return {"items": [{"id": "wrong", "excerpt": "private"}], "citations": []}

    async def ranked(*args, **kwargs):
        raise HTTPException(409, "private details")

    monkeypatch.setattr(search, "transcript_matches", transcript)
    monkeypatch.setattr(similar, "multimodal", ranked)
    body = search.Search(query='show "blue" during "train"')
    from unittest.mock import AsyncMock

    db = AsyncMock()
    response = await search.search(body, {}, db, "text/event-stream")
    chunks = [chunk async for chunk in response.body_iterator]
    assert len(chunks) == 2 and chunks[0].startswith("event: progress\n")
    assert chunks[1].startswith("event: error\n") and "409" in chunks[1]
    assert "private" not in "".join(chunks)
    db.rollback.assert_awaited_once()


async def test_progress_follows_enabled_channels_without_disclosing_query(monkeypatch):
    import json
    from unittest.mock import AsyncMock

    from indexer.api.routes import search, similar, tracks

    async def transcript(*args, all_terms=False):
        return {"items": [], "citations": [], "state": "complete", "coverage": {}}

    async def events(*args, **kwargs):
        return {"items": [], "more": False}

    monkeypatch.setattr(search, "transcript_matches", transcript)
    monkeypatch.setattr(similar, "matches", events)
    monkeypatch.setattr(tracks, "overlap_clips", AsyncMock())
    monkeypatch.setattr(similar, "enabled", lambda *args: False)

    async def run(body):
        stream = await search.search(body, {}, AsyncMock(), "text/event-stream")
        parts = [p async for p in stream.body_iterator]
        assert parts[-1].startswith("event: result\n")
        assert all(p.startswith("event: progress\n") and "sensitive" not in p for p in parts[:-1])
        steps = [json.loads(p.split("data: ", 1)[1]) for p in parts[:-1]]
        times = [step["elapsed_ms"] for step in steps]
        assert times == sorted(times)
        return [step["stage"] for step in steps]

    assert await run(search.Search(query="sensitive")) == [
        "subtitles",
        "ocr",
        "sound",
        "object",
        "mask",
        "face",
        "voice",
        "overlap",
    ]
    text = search.Search(query="sensitive", filters=search.Filters(channels=("subtitle",)))
    assert await run(text) == ["subtitles"]
