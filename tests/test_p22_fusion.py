from types import SimpleNamespace

import pytest

from indexer.search.fuse import rrf, score, top
from indexer.search.moments import combine


def test_audit():
    assert score({"asr": 0.9, "image": 0.7}, {"asr": 1, "image": 1, "ocr": 1}) == pytest.approx(
        8 / 15
    )
    assert top(((str(i), i) for i in range(101)), 1) == [("100", 100)]
    assert top([("B", 1), ("A", 1)], 1) == [("A", 1)]
    assert rrf({"asr": ["a", "b"], "ocr": ["b"]})[0][0] == "b"


def test_caption_boundary_and_source_isolation():
    cues = [SimpleNamespace(start_ms=30000, end_ms=31600, text="காலை")]
    results = combine(
        [
            ("older", "A", 60000, cues, [(31599, 0.75), (31600, 0.8)], [(30000, 0.76)]),
            ("newer", "B", 60000, [], [(31599, 0.82)], []),
        ]
    )
    assert len(results) == 3
    assert (results[0]["video_id"], results[0]["end_ms"]) == ("older", 31600)
    assert results[0]["matches"]["frame"]["at"] == 31599
    assert results[0]["excerpt"] == "காலை"
    assert all(hit["excerpt"] is None for hit in results[1:])
