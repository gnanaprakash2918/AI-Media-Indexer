from indexer.domain.clock import overlaps
from indexer.media.intervals import joins, segments


def test_scene_spans_are_measured_from_video(tmp_path):
    import pytest

    from indexer.media.scenes import scan
    from tools.make_fixture import make

    make(tmp_path)
    rows = scan(tmp_path / "lantern.mp4", 14000, lambda: None)
    assert [(r["start_ms"], r["end_ms"]) for r in rows] == [(0, 4000), (4000, 14000)]
    assert rows[0]["end_pts"] == rows[1]["start_pts"]

    def revoked():
        raise PermissionError

    with pytest.raises(PermissionError):
        scan(tmp_path / "lantern.mp4", 14000, revoked)


def test_interval_join():
    a = [(0, 20), (2, 5), (6, 10), (20, 21)]
    b = [(0, 6), (5, 6), (10, 20), (19, 22)]
    assert set(joins(a, b)) == {
        (i, j) for i, x in enumerate(a) for j, y in enumerate(b) if overlaps(x, y)
    }
    assert list(segments(33000, [1000, 31000])) == [(0, 1000), (1000, 31000), (31000, 33000)]
