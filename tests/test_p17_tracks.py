from indexer.media.tracking import Tracker


def test_ambiguity():
    for rate in [30, 60, 120, 240]:
        tracker = Tracker("session")
        box = (0.1, 0.2, 0.3, 0.4)
        initial = tracker.update(0, [("case", box)])
        assert tracker.update(rate / rate / 10, [("case", box)]) == initial
        assert tracker.update(0.2, [("case", box), ("case", box)]) == [None, None]
        assert tracker.update(0.5, [("case", box)], cut=True) != initial
