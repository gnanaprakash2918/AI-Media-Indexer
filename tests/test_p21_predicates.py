from dataclasses import replace
from pathlib import Path

from indexer.search.ast import Plan
from indexer.search.temporal import Record, evaluate
from tools.oracle import rows


def test_plan():
    plan = Plan.model_validate_json(Path("tests/gold/plan.json").read_bytes())
    data = [Record(r.key, r.video, r.channel, r.start, r.end, r.text) for r in rows]
    reviews = {("a1", "spoke"): ("Mira", "p1"), ("b1", "seen"): ("Mira", "p1")}
    coverage = {("talk-2", "sound", "alarm"): [(3500, 5300)]}

    def run():
        return evaluate(plan, data, reviews, coverage)

    assert run() == ("complete", [("a1", "o1", "b1")])
    data.append(Record("z", "talk-2", "sound", 3800, 3801, "alarm"))
    assert run() == ("complete", [])
    data[-1] = replace(data[-1], start=5300, end=5400)
    assert len(run()[1]) == 1
    data[6] = replace(data[6], uncertainty=1)
    assert run() == ("insufficient_evidence", [])
    data[6] = replace(data[6], uncertainty=0)
    assert evaluate(plan, data, reviews, {}) == ("insufficient_evidence", [])
    assert evaluate(plan, data, {}, coverage) == ("insufficient_evidence", [])
    assert evaluate(plan, data, reviews, coverage, budget=0) == ("partial", [])
