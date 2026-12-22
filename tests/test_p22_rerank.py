from types import SimpleNamespace

import pytest

from indexer.api.routes.compound import ranked
from indexer.search import rerank


def cue(index, text, rank=1):
    return {
        "id": str(index),
        "excerpt": text,
        "rank_score": 1 / (60 + rank),
        "matches": {"transcript": {"score": 0.55, "rank": rank}},
        "explanation": {"confidence": 1},
    }


async def test_distinct_visual_match_beats_incidental_transcript_votes(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: False)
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
