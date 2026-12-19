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


def test_bounded_sequence_requires_same_revision_and_nonoverlap():
    from indexer.search.sequence import Event, ordered_pairs

    first = [Event(0, 900, 1, "a"), Event(1500, 2500, 0.8, "a"), Event(3000, 3100, 0.6, "b")]
    second = [
        Event(899, 910, 1, "a"),
        Event(900, 1200, 1, "a"),
        Event(2700, 2800, 0.9, "a"),
        Event(3100, 3800, 1, "a"),
    ]
    pairs = list(ordered_pairs(first, second, 200))
    assert [(a.start, b.start) for a, b in pairs] == [(0, 900), (1500, 2700)]
    assert list(ordered_pairs(first, second[2:], 199)) == []


def test_reversed_and_ambiguous_frame_pairs_abstain():
    from indexer.search.sequence import frame_events, ordered_pairs

    left, right = frame_events("r", [(0, [0.2, 0.9]), (10, [0.5, 0.5]), (20, [0.75, 0.4])])
    assert not list(ordered_pairs(left, right, 5000))
    assert len(list(ordered_pairs(right, left, 5000))) == 1


def test_sequence_can_use_saved_names_or_original_track_numbers():
    import pytest
    from pydantic import ValidationError

    from indexer.api.routes.sequence import Step

    assert Step(channel="voice", query="River").number is None
    assert Step(channel="face", query=" Atlas ").query == "Atlas"
    assert Step(channel="voice", query="12").number == 12
    assert Step(channel="mask", query="12").number is None
    for query in ("0", "1000000", "w" * 65):
        with pytest.raises(ValidationError):
            Step(channel="face", query=query)


async def test_name_matches_do_not_displace_other_overlapping_clips(monkeypatch):
    from indexer.api.routes import tracks

    async def lookup(db, user, kind, **options):
        items = [{"kind": "face", "fragment_id": i} for i in range(4)] if kind == "face" else []
        return {"items": items[: options["limit"]], "more": False}

    monkeypatch.setattr(tracks, "matches", lookup)
    result = {
        "items": [{"video_id": "movie", "start_ms": 0, "end_ms": 10}],
        "named_clips": {"items": [{"kind": "face", "fragment_id": 0}]},
    }
    await tracks.overlap_clips(None, {}, result, None)
    assert [r["fragment_id"] for r in result["overlap_clips"]["items"]] == [1, 2, 3]
    assert not result["overlap_clips"]["more"]
