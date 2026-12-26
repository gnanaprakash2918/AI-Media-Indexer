"""Keep false answers, unusable model output and missed answers distinct."""

import pytest

from eval import rag_controls as rag
from eval import sparse_scale
from eval.grounding import CASES


def test_fixed_sets_and_explicit_denominators():
    names = {row.name for row in rag.DEVELOPMENT + rag.TRANSFER + rag.VALIDATION}
    assert len(names) == 60
    assert rag.DEVELOPMENT[: len(CASES)] == CASES
    assert sum(e.expected is None for e in rag.DEVELOPMENT) == 15
    assert sum(e.expected is None for e in rag.TRANSFER) == 8
    assert sum(e.expected is None for e in rag.VALIDATION) == 8
    assert rag.summarize(
        [
            {"expected": expected, "outcome": outcome, "correct": correct}
            for expected, outcome, correct in [
                ("answer", "answer", True),
                ("answer", "answer", False),
                ("answer", "abstain", False),
                ("abstain", "answer", False),
                ("abstain", "abstain", True),
                ("abstain", "invalid", False),
            ]
        ]
    ) == {
        "correct": 2,
        "total": 6,
        "answerable": 3,
        "correct_answers": 1,
        "insufficient": 3,
        "false_answers": 1,
        "correct_abstentions": 1,
        "answered": 3,
        "invalid": 1,
    }


async def test_measure_supplied_packets_only_and_keep_abstentions_separate():
    from unittest.mock import AsyncMock

    from eval.grounding import measure

    model = AsyncMock()
    model.predict.return_value = '{"unknown":true}'
    cases = rag.TRANSFER[:2]
    rows = await measure(model, cases=cases)
    assert [r["name"] for r in rows] == [case.name for case in cases]
    assert all(r["outcome"] == "abstain" and not r["correct"] for r in rows)


def test_late_answer_is_ranked_in_a_bounded_pool():
    report = sparse_scale.probe(1003)
    assert report["cues"] == 1003
    assert report["rank"] == 1
    assert report["retained_slots"] <= report["slot_limit"]
    with pytest.raises(ValueError):
        sparse_scale.probe(0)
