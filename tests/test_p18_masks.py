import numpy as np
import pytest

from indexer.media.masks import decode, encode, pieces, protect


def test_masks():
    windows = list(pieces(range(240), 240))
    assert max(map(len, windows)) <= 120 and windows[-1][-1] == 239
    mask = np.eye(20, dtype=bool)
    assert np.array_equal(decode(encode(mask)), mask)
    with pytest.raises(PermissionError):
        protect([True, None, True], 3, True)
