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


def test_inventory_parses_without_importing_or_executing_branches():
    from tools.branch_inventory import family_for, python_features, safe

    routes, symbols, flags = python_features("""
raise AssertionError("never run branch code")
@router.post('/sequence')
async def ordered_search():
    parser.add_argument("--resume")
""")
    assert routes == {"POST /sequence"}
    assert symbols == {"ordered_search"}
    assert flags == {"--resume"}
    assert safe("--resume") == "'--resume"
    assert family_for("POST /sequence") == "Links"


def test_pinned_branch_report_accounts_for_every_source_ref():
    import csv
    import json

    from tools.branch_inventory import INVENTORY, ROUTES, SNAPSHOT

    refs = json.loads(SNAPSHOT.read_text(encoding="utf8"))
    with INVENTORY.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["file"], r["blob"]) for r in rows}) == len(rows)
    assert set(refs) == {name for r in rows for name in r["branches"].split(" | ")}
    with ROUTES.open(encoding="utf8") as f:
        routes = list(csv.DictReader(f))
    assert routes and all(row["family"] != "Inspect" for row in routes)
    assert all(len(sha) == 40 for sha in refs.values())


def test_grounding_requires_the_right_source_and_complete_quote():
    from eval.grounding import CASES

    cases = {item.name: item for item in CASES}
    assert len(cases) == len(CASES)
    case = cases["time"]
    assert not case.correct(None)
    assert not case.correct((1, case.candidates[1]))
    assert not case.correct((2, "noon"))
    assert case.correct((2, case.candidates[1]))
    assert cases["absent"].correct(None)
    assert not cases["absent"].correct((1, "pink"))
    assert cases["color"].correct((2, "A solid yellow screen."))
    assert not cases["color"].correct((1, "A yellow screen."))


async def test_bad_model_output_counts_against_all_grounding_cases():
    from unittest.mock import AsyncMock

    from eval.grounding import CASES, measure

    model = AsyncMock()
    model.predict.return_value = "invalid JSON"
    report = await measure(model)
    assert len(report) == len(CASES)
    assert all(not row["correct"] and row["outcome"] == "invalid" for row in report)


def test_event_coverage_counts_overlaps_once_and_penalizes_spill():
    from tools.event_bench import timing

    assert timing([(100, 300), (200, 400), (450, 650)], (150, 550)) == {
        "observed_ms": 500,
        "correct_ms": 350,
        "extra_ms": 150,
        "missed_ms": 50,
        "precision": 0.7,
        "recall": 0.875,
        "iou": 0.6364,
    }
    assert timing([], (0, 500))["recall"] == 0
    with pytest.raises(ValueError):
        timing([(20, 10)], (0, 500))
