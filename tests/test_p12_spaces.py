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


def test_dense_normalization_and_sparse_weights():
    import numpy as np
    import pytest

    from indexer.providers.onnx import sparse, unit

    np.testing.assert_allclose(unit([[3, 4]], 1, 2), [[0.6, 0.8]])
    for invalid in ([[0, 0]], [[float("nan"), 0]], [[1]], [[1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            unit(invalid, 1, 2)
    assert sparse([0, 8, 8, 1, 2, 3, 7], [2, 0.2, 0.3, 2, 2, 2, -1]) == {8: 0.3}
    with pytest.raises(ValueError):
        sparse([8], [float("inf")])
