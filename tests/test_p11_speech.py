import numpy as np

from indexer.providers.asr import activity, stitch, word_times


def test_speech():
    assert list(activity(np.zeros(32000, dtype=np.int16))) == []
    assert list(activity(np.full(32000, 25, dtype=np.int16)))
    assert word_times(5760000000, 0.1, 0.3) == (5760001600, 5760004800)
    assert list(stitch([(1, 3, "மீ"), (1, 3, "மீ"), (3, 4, "மீ")])) == [(1, 3, "மீ"), (3, 4, "மீ")]
