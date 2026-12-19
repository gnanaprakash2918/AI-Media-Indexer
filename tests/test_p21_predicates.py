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


def test_subtitle_questions_preserve_the_entire_phrase():
    from indexer.search.parse import parse_subtitles

    result = parse_subtitles('When do the subtitles mention "  இரவு العربية  "?')
    assert result.kind == "question" and result.text == "  இரவு العربية  "
    assert parse_subtitles("Where is “station 4” mentioned?").text == "station 4"
    assert parse_subtitles('"case?"').kind == "exact"
    assert parse_subtitles("blue lantern").kind == "terms"
    for unsupported in (
        'Who carried "blue"?',
        'When do the subtitles mention "hi" after "ok"?',
        'When do the subtitles mention "ok" and not "no"?',
        "What happened next?",
    ):
        assert parse_subtitles(unsupported).kind == "unsupported"
    for invalid in ('""', '"   "', 'unmatched"', '"a" "b"', "   "):
        import pytest

        with pytest.raises(ValueError):
            parse_subtitles(invalid)
