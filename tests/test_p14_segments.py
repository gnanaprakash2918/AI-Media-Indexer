import itertools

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


def test_hierarchy_retains_brief_changes_and_deduplicates_static_samples():
    from uuid import uuid4

    import numpy as np

    from indexer.media.boundaries import hierarchy

    rev = uuid4()
    times = [0, 1000, 2000, 2170, 3000, 4000]
    matrix = np.zeros((len(times), 768), dtype="<f4")
    matrix[[0, 1, 3, 4, 5], 0] = 1
    matrix[2, 1] = 1

    def build(split):
        batches = [
            (times[:split], matrix[:split].tobytes()),
            (times[split:], matrix[split:].tobytes()),
        ]
        return list(hierarchy(rev, 5000, batches, [], "fixture"))

    rows = build(2)
    assert rows == build(4)
    assert [(r["start_ms"], r["end_ms"]) for r in rows if r["level"] == "event"] == [
        (0, 2000),
        (2000, 2170),
        (2170, 5000),
    ]
    keys = [r["start_ms"] for r in rows if r["level"] == "keyframe"]
    assert keys == [0, 2000, 2170]
    parents = {r["id"]: r for r in rows}
    for r in rows:
        if r["parent_id"]:
            parent = parents[r["parent_id"]]
            assert parent["start_ms"] <= r["start_ms"] < r["end_ms"] <= parent["end_ms"]


def test_hierarchy_splits_long_audio_at_pauses_and_keeps_every_interval():
    from uuid import uuid4

    from indexer.media.boundaries import hierarchy

    rows = list(hierarchy(uuid4(), 3720001, [], [(10, 500), (6734, 9200), (7200, 8000)], "audio"))
    events = [r for r in rows if r["level"] == "event"]
    chapters = [r for r in rows if r["level"] == "chapter"]
    assert len(chapters) > 12
    assert events[0]["end_ms"] == 6734
    assert events[-1]["end_ms"] == 3720001
    assert all(a["end_ms"] == b["start_ms"] for a, b in itertools.pairwise(events))
    assert max(r["end_ms"] - r["start_ms"] for r in chapters) <= 300000
    assert not any(r["level"] == "keyframe" for r in rows)


def test_preserve_measured_cut_even_when_embeddings_agree(tmp_path):
    import numpy as np

    from indexer.media.boundaries import events
    from indexer.worker.stages.vision import batches
    from tools.make_fixture import make

    make(tmp_path)
    cuts = set()
    times = [ms for batch, _ in batches(tmp_path / "lantern.mp4", 14000, cuts) for ms in batch]
    assert cuts == {4000}
    constant = np.zeros((len(times), 768), dtype="<f4")
    constant[:, 0] = 1
    rows = list(events(14000, [(times, constant.tobytes())], [], cuts))
    assert [event.start for event in rows] == [0, 4000]
    assert rows[1].frames == (4000,)
