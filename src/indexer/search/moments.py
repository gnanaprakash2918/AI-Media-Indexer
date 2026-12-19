"""Group evidence at caption boundaries and fuse rankings without mixing embedding spaces."""

from bisect import bisect_right

from indexer.search.fuse import rrf


def boundaries(duration, cues):
    edges = [0]
    ends = [c.end_ms for c in cues if 0 < c.end_ms < duration]
    while duration - edges[-1] > 40000:
        target = edges[-1] + 30000
        nearby = [t for t in ends if abs(t - target) <= 7500]
        edges.append(min(nearby, key=lambda t: abs(t - target)) if nearby else target)
    return [*edges, duration]


def combine(sources, limit=12, *, literal=()):
    groups: dict[str, dict] = {}
    ranks: dict[str, list] = {"frame": [], "transcript": [], "keyword": []}
    for video, title, duration, cues, frames, texts in sources:
        edges = boundaries(duration, cues)
        keywords = [(hit["start_ms"], hit["score"]) for hit in literal if hit["video_id"] == video]
        for channel, hits in (("frame", frames), ("transcript", texts), ("keyword", keywords)):
            for ms, score in hits:
                i = bisect_right(edges, ms) - 1
                if not 0 <= i < len(edges) - 1:
                    continue
                key = f"{video}/{edges[i]}"
                if key not in groups:
                    groups[key] = {
                        "video_id": video,
                        "title": title,
                        "start_ms": edges[i],
                        "end_ms": edges[i + 1],
                        "matches": {},
                        "cues": [
                            {"text": c.text, "at": c.start_ms}
                            for c in cues
                            if c.end_ms > edges[i] and c.start_ms < edges[i + 1]
                        ],
                    }
                group = groups[key]
                previous = group["matches"].get(channel)
                if previous is None or previous["score"] < score:
                    group["matches"][channel] = {"at": ms, "score": score}
    for key, group in groups.items():
        for channel, match in group["matches"].items():
            ranks[channel].append((match["score"], key))
    rankings = {k: [key for _, key in sorted(hits, reverse=True)] for k, hits in ranks.items()}
    result = []
    for key, rank_score in rrf(rankings)[:limit]:
        group = groups[key]
        group["rank_score"] = rank_score
        matches = group["matches"]
        ms = (matches.get("keyword") or matches.get("transcript") or matches["frame"])["at"]
        closest = sorted(group.pop("cues"), key=lambda c: abs(c["at"] - ms))
        group["excerpt"] = closest[0]["text"] if closest else None
        result.append(group)
    return result
