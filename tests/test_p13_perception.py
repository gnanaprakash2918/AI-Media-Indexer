import pytest

from indexer.providers.caption import validate_caption
from indexer.providers.ocr import changed, source_point


def test_rotation():
    assert source_point((0.7, 0.2), 90) == pytest.approx((0.2, 0.3))
    assert changed(b"GO", b"60")
    with pytest.raises(ValueError):
        validate_caption(["bad"], "Mira", {"frame"}, set())
