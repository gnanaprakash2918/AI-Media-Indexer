import heapq
from collections import defaultdict
from math import isfinite


def score(channels, weights):
    if (
        not weights
        or any(w < 0 or not isfinite(w) for w in weights.values())
        or sum(weights.values()) == 0
    ):
        raise ValueError("Invalid weights")
    if any(not isfinite(s) for s in channels.values()):
        raise ValueError("Invalid scores")
    return sum(w * channels.get(key, 0) for key, w in weights.items()) / sum(weights.values())


def top(rows, k):
    return heapq.nsmallest(k, rows, key=lambda row: (-row[1], row[0]))


def rrf(rankings):
    sums: dict[str, float] = defaultdict(float)
    for hits in rankings.values():
        for i, key in enumerate(dict.fromkeys(hits), 1):
            sums[key] += 1 / (60 + i)
    return top(sums.items(), len(sums))
