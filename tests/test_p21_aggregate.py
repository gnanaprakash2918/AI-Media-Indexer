from types import SimpleNamespace

from indexer.search.aggregate import Intervals, parse_measure


def test_timeline_questions_keep_quotes_and_reject_unchecked_relations():
    assert parse_measure('How many times was "blue" said?').operation == "count"
    assert parse_measure('Last occurrence of "blue"').operation == "last"
    assert parse_measure("How many times did the alarm sound?").channel == "sound"
    assert parse_measure("How many times did the alarm sound?").text == "alarm"
    assert parse_measure("how long did River speak?").channel == "voice"
    assert parse_measure("last appearance of Atlas").channel == "face"
    assert parse_measure('Count "தமிழ் Text"').text == "தமிழ் Text"
    assert parse_measure('all occurrences of "give it back"').operation == "all"
    assert parse_measure('when was "blue" mentioned?') is None
    assert parse_measure('count "a" after "b"') is None
    assert parse_measure("first time Dr Rao appears after the warning") is None
    assert parse_measure('count ""') is None


def test_measure_before_page_unions_overlaps_never_mixes_recordings():
    def record(i):
        return SimpleNamespace(id=i, video=i, title="Generated", duration_ms=99999)

    stats = Intervals("count", offset=1, limit=1)
    for v in range(2):
        stats.source(record(v))
        for a, b in [(0, 100), (0, 100), (10, 20), (50, 150), (150, 160), (500, 700)]:
            stats.add(a, b)
    result = stats.summary()
    assert result["count"] == 6 and result["total_ms"] == 720 and result["matched_recordings"] == 2
    assert result["more"] and len(result["clips"]) == 1
    assert result["clips"][0]["start_ms"] == 150
    for op, expected in [("first", (0, 150)), ("last", (500, 700))]:
        scan = Intervals(op, offset=0, limit=10)
        for v in range(2):
            scan.source(record(v))
            for a, b in [(0, 100), (50, 150), (500, 700)]:
                scan.add(a, b)
        summary = scan.summary()
        assert [(c["start_ms"], c["end_ms"]) for c in summary["clips"]] == [expected, expected]
        assert summary["count"] == 4
    assert Intervals("count", 0, 10).summary()["count"] is None
