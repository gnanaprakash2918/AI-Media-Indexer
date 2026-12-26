import heapq
from collections import defaultdict
from math import isfinite

RRF_OFFSET = 60
CAPTION_CHANNELS = ("keyword", "transcript", "bm25")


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


def vote_weight(matches, channel):
    signal = matches[channel]
    if signal["score"] <= 0:
        return 0.0
    # Count only the strongest weighted vote from a single caption. On a
    # tie prefer exact terms, then semantic retrieval, then partial words.
    if channel in CAPTION_CHANNELS:
        competing = [k for k in CAPTION_CHANNELS if k in matches and matches[k]["score"] > 0]
        if len(competing) > 1 and channel != max(
            competing,
            key=lambda k: matches[k].get("weight", 1.0) / (RRF_OFFSET + matches[k]["rank"]),
        ):
            return 0.0
    return signal.get("weight", 1.0)


def rrf(rankings, *, weight=None):
    sums: dict[str, float] = defaultdict(float)
    for channel, hits in rankings.items():
        for i, key in enumerate(dict.fromkeys(hits), 1):
            value = 1.0 if weight is None else weight(channel, key)
            sums[key] += value / (RRF_OFFSET + i)
    return top(sums.items(), len(sums))
