import pytest

from eval.score import evaluate


def test_unique_hits():
    def hit(video, start=0):
        return {"video_id": video, "revision_id": "r1", "start_ms": start, "end_ms": start + 1000}

    truth = {
        "query_id": "q",
        "accepted_occurrences": [hit("a"), hit("a", 3000)],
        "tolerance_ms": 0,
        "source_group": "g",
        "expected_action": "answer",
    }
    prediction = {
        "query_id": "q",
        "ordered_hits": [hit("b"), hit("a"), hit("a")],
        "status": "complete",
    }
    result = evaluate([truth], [prediction])
    assert result["mrr"] == 0.5 and result["recall@10"] == 0.5
    with pytest.raises(ValueError):
        evaluate([truth], [])
    with pytest.raises(ValueError):
        evaluate([truth], [prediction, prediction])
    assert (
        evaluate([truth], [dict(prediction, ordered_hits=[], status="abstain")])["recall@10"] == 0
    )
