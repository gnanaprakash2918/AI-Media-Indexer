from types import SimpleNamespace

import pytest

from indexer.search.fuse import rrf, score, top
from indexer.search.moments import combine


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
        ("x" * 190, "x" * 160, True),
    ],
)
async def test_all_media_includes_visual_candidates_without_claims(
    monkeypatch, query, expected, shortened
):
    from indexer.api.routes import search, similar, tracks

    calls = []

    async def transcript(*args):
        return {"items": [], "citations": [], "state": "complete", "answer": None}

    async def ranked(body, *args, **kwargs):
        calls.append((body.query, kwargs["channels"]))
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
