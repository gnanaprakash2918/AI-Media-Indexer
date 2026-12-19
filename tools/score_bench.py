"""Measure exact scoring separately from disk, query encoding and GPU startup."""

import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from indexer.api.routes.similar import text_scores
from indexer.providers.local import unpack


def measure(count=8192, rounds=5):
    rng = np.random.default_rng(1729)
    data = rng.standard_normal((count + 1, 1024), dtype=np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    cues = [SimpleNamespace(id=i, version=1, start_ms=i * 5000) for i in range(count)]
    vectors = {(c.id, 1): data[c.id].astype("<f4").tobytes() for c in cues}
    query = data[-1]

    def scalar():
        return np.array([float(unpack(vectors[c.id, c.version], 1, 1024)[0] @ query) for c in cues])

    def matrix():
        return np.array([score for _, score, _ in text_scores(cues, vectors, query)])

    baseline = scalar()
    trial = matrix()
    delta = float(np.abs(baseline - trial).max())
    same = np.array_equal(np.argsort(-baseline)[:20], np.argsort(-trial)[:20])
    if delta > 1e-6 or not same:
        raise AssertionError("Score or rank mismatch on fixed synthetic input")
    timings: dict[str, list[float]] = {"scalar": [], "matrix": []}
    cases = [("scalar", scalar), ("matrix", matrix)]
    for i in range(rounds):
        for key, method in cases if i % 2 == 0 else reversed(cases):
            before = perf_counter()
            method()
            timings[key].append((perf_counter() - before) * 1000)
    return {
        "vectors": count,
        "dimensions": 1024,
        "rounds": rounds,
        "median_ms": {k: round(median(times), 3) for k, times in timings.items()},
        "top20_identical": same,
        "max_difference": delta,
    }


if __name__ == "__main__":
    print(json.dumps(measure()))
