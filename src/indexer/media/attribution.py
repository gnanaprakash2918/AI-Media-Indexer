from math import isfinite


def verdict(scores, *, authorized, enumerated, sync_ms, coverage, overlap, dubbed, offscreen=False):
    if not authorized or not enumerated or dubbed or not isfinite(sync_ms) or abs(sync_ms) > 80:
        return "unknown"
    if overlap:
        return "overlap"
    if not scores:
        return "offscreen" if offscreen else "unknown"
    if any(not 0 <= p <= 1 for p in scores) or not 0.95 <= coverage <= 1:
        return "unknown"
    best, second = sorted([*scores, 0], reverse=True)[:2]
    return "visible" if best >= 0.95 and best - second >= 0.2 and not offscreen else "unknown"
