from pathlib import Path

from indexer.media.decode import frames
from indexer.media.refine import transitions


def test_luma():
    decoded = frames(Path(".local/fixtures/lantern.mp4"), 3800, 4250, allowed=(0, 14000))
    assert list(
        transitions(
            (time, frame.to_ndarray(format="rgb24")[:, :, 2].mean() > 100)
            for time, frame in decoded
        )
    ) == [(3960, 4000, True)]
    assert list(transitions([(0, True), (32, False), (45, True)])) == [
        (None, 0, True),
        (0, 32, False),
        (32, 45, True),
    ]
