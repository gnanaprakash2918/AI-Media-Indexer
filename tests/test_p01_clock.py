import json
from fractions import Fraction
from pathlib import Path

import pytest

from indexer.domain.clock import (
    duration_union,
    first_tick_at_or_after,
    format_elapsed,
    intersect,
    parse_elapsed,
    to_elapsed,
    window_owner,
)
from indexer.domain.types import Span, StreamClock


def test_clock():
    source = Span(start_pts=1, end_pts=2, origin_pts=0, tb_num=1, tb_den=90000, continuity_id="c")
    assert Span.model_validate_json(source.model_dump_json()) == source
    with pytest.raises(ValueError):
        Span.model_validate({**source.model_dump(), "end_ms": 12})
    for origin, num, den, ms, expected in json.loads(Path("tests/gold/clocks.json").read_text()):
        clock = StreamClock(origin_pts=origin, tb_num=num, tb_den=den)
        assert first_tick_at_or_after(ms, clock) == int(expected)
        assert (
            to_elapsed(int(expected) - 1, clock)
            < Fraction(ms, 1000)
            <= to_elapsed(int(expected), clock)
        )
    assert format_elapsed(parse_elapsed("99:59:59.9996")) == "100:00:00.000"
    with pytest.raises(ValueError):
        parse_elapsed("00:99:99.999")
    assert duration_union([(1, 5), (3, 4), (4, 7), (9, 10)]) == 7
    assert not intersect((1, 3), (3, 9))
    assert window_owner(599, 601, 600) == 1
    with pytest.raises(ValueError):
        Span(start_pts=5, end_pts=5, origin_pts=0, tb_num=1, tb_den=25, continuity_id="a")


def test_long_schedule():
    clock = StreamClock(origin_pts=0, tb_num=1001, tb_den=30000)
    for step, count in [(5000, 86400), (60000, 7200)]:
        for i in range(count):
            tick = first_tick_at_or_after(step * i, clock)
            assert (tick - 1) * 1001000 < step * i * 30000 <= tick * 1001000


def test_vfr_discontinuity():
    for region in json.loads(Path("tests/gold/presentation.json").read_text()):
        clock = StreamClock(origin_pts=region["present"][0], tb_num=1, tb_den=1000)
        times = sorted(to_elapsed(int(t), clock) * 1000 for t in region["decode"])
        assert times[0] == 0
        assert [str(first_tick_at_or_after(int(ms), clock)) for ms in times] == region["present"]
