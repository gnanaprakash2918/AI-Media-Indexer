from pathlib import Path

from indexer.media.sampler import guards, sample


def test_guard_and_change():
    assert len(guards(360000000)) == 72000
    report = sample(Path(".local/fixtures/lantern.mp4"), 14000)
    assert report.guards == [(0, 0), (5000, 5000), (10000, 10000)]
    assert 4000 in report.extra and len(report.extra) <= 12
    assert report.decoded == 350 and report.inspected == 56
    assert report.complete_for_absence is False
