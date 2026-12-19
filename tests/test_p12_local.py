import pytest

from indexer.providers.local import validate_result


def test_untrusted_tower_output():
    raw = {"nearest": 1, "score": 0.28}
    assert validate_result(raw, [0, 4000]) == {"start_ms": 4000, "score": 0.28}
    for row in (
        {"nearest": -1, "score": 0.28},
        {"nearest": 2, "score": 0.28},
        {"nearest": 1, "score": float("nan")},
        {"nearest": True, "score": 0.7},
    ):
        with pytest.raises(ValueError):
            validate_result(row, [0, 4000])
