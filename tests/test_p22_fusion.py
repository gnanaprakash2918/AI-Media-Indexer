import pytest

from indexer.search.fuse import rrf, score, top


def test_audit():
    assert score({"asr": 0.9, "image": 0.7}, {"asr": 1, "image": 1, "ocr": 1}) == pytest.approx(
        8 / 15
    )
    assert top(((str(i), i) for i in range(101)), 1) == [("100", 100)]
    assert top([("B", 1), ("A", 1)], 1) == [("A", 1)]
    assert rrf({"asr": ["a", "b"], "ocr": ["b"]})[0][0] == "b"
