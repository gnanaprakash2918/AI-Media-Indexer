import heapq
from collections import defaultdict
from math import isfinite

RRF_OFFSET = 60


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
    # The lexical and semantic lists can describe the same caption. Keep
    # both observations, but count only the stronger weighted vote. An early
    # substring hit must not erase a stronger semantic match. Ties go to terms.
    if channel in ("transcript", "keyword"):
        other = matches.get("keyword" if channel == "transcript" else "transcript")
        if other and other["score"] > 0:
            current = signal.get("weight", 1.0) / (RRF_OFFSET + signal["rank"])
            alternative = other.get("weight", 1.0) / (RRF_OFFSET + other["rank"])
            if alternative > current or (alternative == current and channel == "transcript"):
                return 0.0
    return signal.get("weight", 1.0)


def rrf(rankings, *, weight=None):
    sums: dict[str, float] = defaultdict(float)
    for channel, hits in rankings.items():
        for i, key in enumerate(dict.fromkeys(hits), 1):
            value = 1.0 if weight is None else weight(channel, key)
            sums[key] += value / (RRF_OFFSET + i)
    return top(sums.items(), len(sums))
