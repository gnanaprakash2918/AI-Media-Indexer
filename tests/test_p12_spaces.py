import pytest

from indexer.search.spaces import normalize, project, vector


def test_reuse():
    text, spans = normalize("Straße e\u0301")
    assert text == "strasse é" and spans[-1] == (7, 9)
    calls = []

    def encode(x):
        calls.append(x)
        return [0.2, 0.4]

    results = list(project(["a"] * 3, encode, 2))
    assert len(results) == 3 and calls == ["a"]
    for bad in ([0.5], [1, float("nan")]):
        with pytest.raises(ValueError):
            vector(bad, 2)
