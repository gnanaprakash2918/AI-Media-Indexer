from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from indexer.api.routes import search, similar, tracks
from indexer.api.routes.compound import ranked
from indexer.search import explain, rerank
from indexer.search.intent import media_intent
from indexer.search.moments import combine


def cue(index, text, rank=1):
    return {
        "id": str(index),
        "excerpt": text,
        "rank_score": 1 / (60 + rank),
        "matches": {"transcript": {"score": 0.55, "rank": rank}},
        "explanation": {"confidence": 1},
    }


@pytest.mark.parametrize("neural", [False, True])
async def test_distinct_visual_match_beats_incidental_transcript_votes(monkeypatch, neural):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: neural)

    async def predict(request, times):
        return [6.0] * len(times)

    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [cue(i, "unrelated", i + 1) for i in range(12)]
    for i, row in enumerate(rows):
        row["rank_score"] += 1 / (91 + i)
        row["matches"]["frame"] = {"score": 0.058 - i / 2000, "rank": 31 + i}
        row["matches"]["transcript"]["score"] = 0.501 - i / 200
    rows.append(
        {
            "id": "visual",
            "matches": {"frame": {"score": 0.128, "rank": 1}},
            "explanation": {"confidence": 1},
            "rank_score": 1 / 61,
        }
    )
    hits = await rerank.rerank("lifting a cup", rows, limit=1)
    assert hits[0]["id"] == "visual"
    assert hits[0]["explanation"]["confidence"] == 1
    assert hits[0]["explanation"]["rerank"]["score"] > hits[1]["explanation"]["rerank"]["score"]
    # A visual near-tie should not suppress a distinct semantic caption.
    rows[-1]["matches"]["frame"]["score"] = 0.059
    rows[0]["matches"]["transcript"]["score"] = 0.86
    assert (await rerank.rerank("lifting a cup", rows))[0]["id"] == "0"


@pytest.mark.parametrize(
    ("query", "winner"),
    [("holding a cup", "image"), ("talking about a cup", "speech")],
)
async def test_query_changes_both_cutoff_and_rerank(monkeypatch, query, winner):
    async def predict(request, times):
        return [10.0] * len(times)

    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    monkeypatch.setattr(rerank.local, "rank", predict)
    sources = [
        ("image", "A", 9000, [], [(100, 0.2)], []),
        (
            "speech",
            "B",
            9000,
            [SimpleNamespace(start_ms=0, end_ms=800, text="cup")],
            [],
            [(0, 0.8)],
        ),
    ]
    plan = media_intent(query)
    assert combine(sources, focus=plan.focus, limit=1)[0]["video_id"] == winner
    rows = combine(sources, focus=plan.focus)
    for row in rows:
        row["explanation"] = explain.combined(row)
    hits = await rerank.rerank(plan.speech, rows, limit=1)
    assert hits[0]["video_id"] == winner
    for hit in hits:
        votes = hit["explanation"]["votes"]
        assert sum(v.get("weight", 1) / (60 + v["rank"]) for v in votes) == pytest.approx(
            hit["rank_score"]
        )


async def test_all_independent_signals_contribute_only_at_shared_tick(monkeypatch):
    plan = media_intent("holding a cup while talking about trains and the sign reads EXIT")
    assert (plan.visual, plan.speech, plan.screen) == ("holding a cup", "trains", "EXIT")
    assert {"frame", "transcript", "ocr"} <= plan.focus
    assert not media_intent("rainbow").focus and not media_intent("காலை").focus
    cue = SimpleNamespace(start_ms=0, end_ms=1000, text="trains")
    sources = [("a", "A", 10000, [cue], [(200, 0.1)], [(0, 0.6)])]
    tick = {
        "video_id": "a",
        "start_ms": 200,
        "end_ms": 800,
        "confidence": 0.9,
        "label": "EXIT",
        "fragment_id": "x",
    }
    events = [
        dict(tick, kind=k, label=k, fragment_id=k)
        for k in ("object", "sound", "face", "voice", "mask")
    ]
    rows = combine(
        sources,
        literal=[{"video_id": "a", "start_ms": 0, "score": 1}],
        events=events,
        screen=[tick, dict(tick, start_ms=201, fragment_id="y")],
        focus=plan.focus,
    )
    assert len(rows) == 2
    assert set(rows[1]["matches"]) == {"ocr", "sound", "object", "face", "voice", "mask"}
    for row in rows:
        row["explanation"] = explain.combined(row)
    assert len(rows[0]["matches"]) == 9
    assert len(rows[0]["explanation"]["votes"]) == 8

    async def predict(request, times):
        assert request["passages"] == ["trains"]
        return [7.0]

    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    monkeypatch.setattr(rerank.local, "rank", predict)
    hits = await rerank.rerank(plan.speech, rows)
    info = hits[0]["explanation"]["rerank"]
    assert set(info["contributions"]) == {
        "fusion",
        "frame",
        "transcript",
        "object",
        "sound",
        "face",
        "voice",
        "mask",
        "ocr",
    }
    assert min(info["contributions"].values()) > 0
    assert sum(info["contributions"].values()) == pytest.approx(info["score"], abs=0.000001)
    assert "logit" not in hits[1]["explanation"]["rerank"]


async def test_fast_search_routes_mixed_clauses_and_preserves_lexical_scope(monkeypatch):
    video = uuid4()
    db = AsyncMock()
    db.scalar.return_value = 1
    request = search.Search(
        query="holding a cup while talking about trains and the sign reads EXIT",
        filters=search.Filters(video_ids=(video,), language="en"),
    )
    lexical = AsyncMock(
        return_value={"items": [], "citations": [], "state": "complete", "coverage": {}}
    )
    monkeypatch.setattr(search, "transcript_matches", lexical)
    monkeypatch.setattr(tracks, "overlap_clips", AsyncMock())
    monkeypatch.setattr(similar, "enabled", lambda *args: True)
    frame = AsyncMock(return_value="frame-vector")
    text = AsyncMock(return_value=[bytes(4096)])
    monkeypatch.setattr(similar, "question_vector", frame)
    monkeypatch.setattr(similar.captions, "encode", text)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    predict = AsyncMock(return_value=[3.0])
    monkeypatch.setattr(rerank.local, "rank", predict)
    seen = {}

    async def events(db, user, kind, **kw):
        assert kw["video_ids"] == (video,)
        seen[kind] = kw
        return {"items": [], "more": False}

    async def sources(db, user, statement, visual, **kw):
        assert visual == "frame-vector" and kw["language"] == "en"
        cue = SimpleNamespace(id=uuid4(), text="two trains", start_ms=0, end_ms=900, language="en")
        row = SimpleNamespace(video=video, title="A", duration_ms=10000, has_video=True)
        yield row, [(100, 0.3)], [cue], [(0, 0.55, cue.id)]

    monkeypatch.setattr(similar, "matches", events)
    monkeypatch.setattr(similar, "scored_sources", sources)
    result = await search.search(
        request, {"library_id": uuid4(), "tenant_id": uuid4(), "epoch": 1}, db
    )
    assert lexical.await_args.args[-1].text == request.query
    frame.assert_awaited_once_with("holding a cup")
    assert text.await_args.args[0] == ["trains"]
    assert predict.await_args.args[0]["query"] == "trains"
    assert seen["ocr"]["selector"] == "EXIT"
    assert "cup" in seen["object"]["event_terms"] and "sound" in seen
    for kind in ("voice", "face", "mask"):
        assert seen[kind]["event_terms"] == [request.query.lower()]
    hit = result["retrieval"]["items"][0]
    assert set(hit["explanation"]["rerank"]["contributions"]) == {"frame", "transcript", "fusion"}


async def test_fast_visual_match_survives_literal_mention_without_dense_index(monkeypatch):
    db = AsyncMock()
    db.scalar.return_value = 1
    user = {"library_id": uuid4(), "tenant_id": uuid4(), "epoch": 1}
    video = uuid4()
    caption = {
        "id": uuid4(),
        "video_id": video,
        "start_ms": 0,
        "end_ms": 900,
        "language": "es",
        "score": 1,
        "excerpt": "holding a cup",
        "explanation": explain.direct("terms"),
    }
    lexical = {"items": [caption], "citations": [], "state": "complete", "coverage": {}}
    monkeypatch.setattr(search, "transcript_matches", AsyncMock(return_value=lexical))
    monkeypatch.setattr(tracks, "overlap_clips", AsyncMock())
    monkeypatch.setattr(similar, "matches", AsyncMock(return_value={"items": [], "more": False}))
    monkeypatch.setattr(similar, "enabled", lambda *args: not args)
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="image"))
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    predict = AsyncMock()
    monkeypatch.setattr(rerank.local, "rank", predict)

    async def sources(*args, **kwargs):
        yield (
            SimpleNamespace(video=video, title="Speech", duration_ms=1000, has_video=False),
            [],
            [],
            [],
        )
        yield (
            SimpleNamespace(video=uuid4(), title="Silent", duration_ms=5000, has_video=True),
            [(100, 0.25)],
            [],
            [],
        )

    monkeypatch.setattr(similar, "scored_sources", sources)
    result = await search.search(search.Search(query="holding a cup"), user, db)
    winner, mention = result["retrieval"]["items"]
    assert winner["title"] == "Silent" and mention["language"] == "es"
    assert (
        result["items"][0]["explanation"]["confidence"] == mention["explanation"]["confidence"] == 1
    )
    assert result["retrieval"]["missing"] == ["multilingual"]
    predict.assert_not_awaited()


@pytest.mark.parametrize(("query", "first"), [("hear a car", "sound"), ("car visible", "object")])
async def test_sound_and_object_compete_by_intent_even_without_encoders(monkeypatch, query, first):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: False)
    sources = [("a", "A", 9000, [], [], [])]
    events = [
        {
            "video_id": "a",
            "kind": kind,
            "start_ms": tick,
            "end_ms": tick + 500,
            "label": "car",
            "fragment_id": kind,
            "confidence": 0.7,
        }
        for kind, tick in (("sound", 0), ("object", 1000))
    ]
    rows = combine(sources, events=events, focus=media_intent(query).focus)
    for row in rows:
        row["explanation"] = explain.combined(row)
    hits = await rerank.rerank(query, rows)
    assert first in hits[0]["matches"]
    assert hits[0]["explanation"]["rerank"]["score"] > hits[1]["explanation"]["rerank"]["score"]
    # No requested index is available. The remaining signals retain their full weight.
    fallback = combine(sources, events=events, focus=media_intent("says car").focus)
    assert all(row["rank_score"] == pytest.approx(1 / 61) for row in fallback)


async def test_cross_encoder_promotes_direct_answer_with_no_confidence_inflation(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    rows = [cue(1, "The train platform is closing"), cue(2, "It leaves from track nine", 2)]
    rows[1]["matches"]["face"] = {"text": "Private Person", "score": 1.0, "rank": 5}
    rows[1]["matches"]["voice"] = {"text": "Private Name", "score": 1.0, "rank": 9}

    async def predict(request, times):
        assert request == {
            "channel": "reranker",
            "query": "Which platform?",
            "passages": [r["excerpt"] for r in rows],
        }
        return [-6, 8]

    monkeypatch.setattr(rerank.local, "rank", predict)
    hits = await rerank.rerank("Which platform?", rows)
    assert hits[0]["id"] == "2"
    assert hits[0]["explanation"]["confidence"] == 1
    assert hits[0]["explanation"]["rerank"]["prior"] == 2
    assert hits[0]["explanation"]["rerank"]["logit"] == 8
    assert hits[0]["rank_score"] == 1 / 62


async def test_confidence_wins_over_rerank_score_and_includes_unscored_tail(monkeypatch):
    monkeypatch.setattr(rerank, "window_size", lambda: 3)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: False)
    rows = [cue(1, "red ball"), cue(2, "blue", 5), cue(3, "red", 2), cue(4, "other", 6)]
    for hit, level in zip(rows, [0, 2, 2, 1], strict=True):
        hit["explanation"]["confidence"] = level
    hits = await rerank.rerank("red ball", rows, limit=1)
    assert [h["id"] for h in hits] == ["3", "2", "4", "1"]
    assert hits[0]["explanation"]["rerank"]["prior"] == 3
    assert "rerank" not in hits[2]["explanation"]


async def test_dedup_bounded_window_and_unknown_language(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    calls = []

    async def predict(request, times):
        calls.append(request["passages"])
        return [1.0] * len(times)

    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [cue(i, "Red ball") for i in range(30)]
    rows[3]["language"] = "es"
    rows[3]["excerpt"] = "pelota roja"
    hits = await rerank.rerank("Red ball", rows)
    assert calls == [["Red ball"]]
    assert "rerank" not in hits[20]["explanation"]
    assert "logit" not in rows[3]["explanation"]["rerank"]
    await rerank.rerank("நிறம்", rows)
    await rerank.rerank("pelota", rows, language="es")
    assert len(calls) == 1


@pytest.mark.parametrize("failure", ["timeout", "missing", "invalid"])
async def test_safe_fallback_and_silent_footage(monkeypatch, failure):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: failure != "missing")

    async def predict(request, times):
        if failure == "timeout":
            raise TimeoutError
        return [float("nan")] * len(times)

    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [cue(i, "The red car") for i in range(5)]
    rows.append(
        {
            "id": "silent",
            "rank_score": 1 / 80,
            "matches": {"frame": {"rank": 4, "score": 0.2}},
            "explanation": {},
        }
    )
    hits = await rerank.rerank("red car", rows, limit=2)
    assert hits[1]["id"] == "silent"
    assert len(hits) == 6 and all(h["explanation"]["rerank"]["method"] == "signals" for h in hits)
    assert await rerank.rerank("red car", []) == []


def test_joint_rerank_prefers_balanced_clauses_and_does_not_admit_failed_facet():
    source = SimpleNamespace(video_id="video", title="Sample")

    def entry(i, values):
        ms = i * 10000
        span = SimpleNamespace(
            id=i,
            version=1,
            appearance="A",
            turn="B",
            voice="River",
            face="Atlas",
            excerpt="strike",
            start_ms=ms,
            end_ms=ms + 4000,
        )
        return (source, ms, span, values)

    hits = ranked(
        [
            entry(1, [0.7, 0.7, 0.001]),
            entry(2, [0.6, 0.6, 0.6]),
            entry(3, [0.1, 0.1, 0.9]),
            entry(4, [0.8, 0.9, -0.2]),
        ],
        [("appearance", "green"), ("action", "bowling"), ("place", "stadium")],
        4,
    )
    assert len(hits) == 3
    assert hits[0]["frame_ms"] == 20000
    info = hits[0]["explanation"]["rerank"]
    assert info["weakest_rank"] == 2 and info["prior"] == 2
