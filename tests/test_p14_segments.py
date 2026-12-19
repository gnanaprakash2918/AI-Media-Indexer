from indexer.domain.clock import overlaps
from indexer.media.intervals import joins, segments


def test_interval_join():
    a = [(0, 20), (2, 5), (6, 10), (20, 21)]
    b = [(0, 6), (5, 6), (10, 20), (19, 22)]
    assert set(joins(a, b)) == {
        (i, j) for i, x in enumerate(a) for j, y in enumerate(b) if overlaps(x, y)
    }
    assert list(segments(33000, [1000, 31000])) == [(0, 1000), (1000, 31000), (31000, 33000)]
