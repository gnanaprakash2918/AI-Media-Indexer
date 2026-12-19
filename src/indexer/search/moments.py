"""Fuse independent rankings only at overlapping times in the same recording."""

from bisect import bisect_left
from collections import defaultdict

from indexer.search.fuse import rrf


def moments(cues, frames, texts, keywords, duration):
    """Retain each cue's identity, including simultaneous translated captions."""
    by_id = {getattr(c, "id", c.start_ms): c for c in cues}
    spans = {}
    for at, value, *ids in texts:
        key = ids[0] if ids else at
        c = by_id[key]
        spans[key] = (at, c.end_ms, c.text, {"transcript": {"at": at, "score": value}})
    for hit in keywords:
        at = hit["start_ms"]
        key = hit.get("id", at)
        cue = by_id.get(key)
        end = hit.get("end_ms", getattr(cue, "end_ms", at))
        excerpt = hit.get("excerpt", getattr(cue, "text", None))
        spans.setdefault(key, (at, end, excerpt, {}))[3]["keyword"] = {
            "at": at,
            "score": hit["score"],
        }

    ordered = sorted(frames)
    times = [at for at, _ in ordered]
    used = bytearray(len(times))
    for key, (start, end, excerpt, matches) in spans.items():
        end = min(duration, end)
        if not 0 <= start < end:
            continue
        left, right = bisect_left(times, start), bisect_left(times, end)
        if left < right:
            # Endpoints are exclusive. A nearby scene is never evidence for this cue.
            at, value = max(ordered[left:right], key=lambda pair: pair[1])
            matches["frame"] = {"at": at, "score": value}
            used[left:right] = bytes([1]) * (right - left)
        yield f"cue/{key}", start, end, excerpt, matches

    # Preserve silent footage and gaps independently, bounding preview duration.
    best: dict[int, tuple[int, float]] = {}
    for i, (at, value) in enumerate(ordered):
        if used[i] or not 0 <= at < duration:
            continue
        slot = at // 10000
        if slot not in best or value > best[slot][1]:
            best[slot] = (at, value)
    for slot, (at, value) in best.items():
        yield (
            f"frame/{slot}",
            max(0, at - 2000),
            min(duration, at + 4000),
            None,
            {"frame": {"at": at, "score": value}},
        )


def combine(sources, limit=12, *, literal=(), require_overlap=False):
    groups: dict[str, dict] = {}
    ranks: dict[str, list] = defaultdict(list)
    keywords: dict[object, list] = defaultdict(list)
    for hit in literal:
        keywords[hit["video_id"]].append(hit)
    for video, title, duration, cues, frames, texts in sources:
        for uid, start, end, excerpt, matches in moments(
            cues, frames, texts, keywords[video], duration
        ):
            aligned = "frame" in matches and len(matches) > 1
            if require_overlap and not aligned:
                continue
            key = f"{video}/{uid}"
            groups[key] = {
                "video_id": video,
                "title": title,
                "start_ms": start,
                "end_ms": end,
                "matches": matches,
                "excerpt": excerpt,
                "cue_id": uid.removeprefix("cue/") if uid.startswith("cue/") else None,
                "id": key,
                "alignment": "overlap" if aligned else "single",
            }
            for channel, match in matches.items():
                ranks[channel].append((match["score"], key))
    rankings = {
        k: [key for _, key in sorted(hits, key=lambda h: -h[0])] for k, hits in ranks.items()
    }
    # Equal literal scores have no meaningful order. In a constrained query all
    # candidates satisfy the phrase, so rank by visual similarity alone.
    if require_overlap:
        rankings = {"frame": rankings.get("frame", [])}
    for channel, keys in rankings.items():
        for rank, key in enumerate(keys, 1):
            groups[key]["matches"][channel]["rank"] = rank
    return [dict(groups[key], rank_score=value) for key, value in rrf(rankings)[:limit]]
