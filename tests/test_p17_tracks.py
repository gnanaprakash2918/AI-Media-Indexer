from indexer.media.tracking import Tracker


def test_ambiguity():
    for rate in [30, 60, 120, 240]:
        tracker = Tracker("session")
        box = (0.1, 0.2, 0.3, 0.4)
        initial = tracker.update(0, [("case", box)])
        assert tracker.update(rate / rate / 10, [("case", box)]) == initial
        assert tracker.update(0.2, [("case", box), ("case", box)]) == [None, None]
        assert tracker.update(0.5, [("case", box)], cut=True) != initial


def test_sampled_face_spans_preserve_gaps_cuts_and_ticks():
    from indexer.api.routes.tracks import track_query
    from indexer.worker.stages.tracks import face_spans

    def frame(ms, found=True, cut=False):
        boxes = [[[0.1, 0.1, 0.6, 0.6], 0.92]] if found else []
        return [ms, ms + 40, ms * 90, 1, 90000, cut, boxes]

    data = [frame(0), frame(200), frame(400, False), frame(600), frame(800, cut=True)]
    results = face_spans(data, 0, 1000)
    assert [(r["start_ms"], r["end_ms"]) for r in results] == [(0, 240), (600, 640), (800, 840)]
    assert results[0]["detections"][1]["pts"] == 18000
    assert results[0]["detections"][0]["box"]["tb"] == [1, 90000]
    assert track_query("faces") == ("face", None, "")
    assert track_query("face 1 saying hello") is None
    assert track_query("face with saying") == ("face", None, "saying")
    assert track_query("face 1 with hello") == ("face", 1, "hello")


def test_bad_detection_fails_closed():
    import pytest

    from indexer.worker.stages.tracks import face_spans

    for row in [[0, 40, 1, 1, 10, False, []], [0, 40, 0, 1, 10, False, [[[0, 0, 2, 2], 0.9]]]]:
        with pytest.raises(ValueError):
            face_spans([row], 0, 1200)
