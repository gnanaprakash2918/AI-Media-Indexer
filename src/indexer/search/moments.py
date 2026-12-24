"""Fuse independent rankings only at overlapping times in the same recording."""

from bisect import bisect_left
from collections import defaultdict

from indexer.search import people
from indexer.search.explain import combined_basis
from indexer.search.fuse import rrf, vote_weight


def moments(cues, frames, texts, keywords, duration, screen):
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
    # Keep the strongest matching screen observation at each measured tick.
    signs: dict[int, dict] = {}
    joined = set()
    for hit in screen:
        tick = hit["start_ms"]
        if tick not in signs or hit["confidence"] > signs[tick]["confidence"]:
            signs[tick] = hit
    for key, (start, end, excerpt, matches) in spans.items():
        end = min(duration, end)
        if not 0 <= start < end:
            continue
        left, right = bisect_left(times, start), bisect_left(times, end)
        at = start
        if left < right:
            # Endpoints are exclusive. A nearby scene is never evidence for this cue.
            at, value = max(ordered[left:right], key=lambda pair: pair[1])
            matches["frame"] = {"at": at, "score": value}
            used[left:right] = bytes([1]) * (right - left)
        if at in signs:
            hit = signs[at]
            matches["ocr"] = {"at": at, "score": hit["confidence"], "text": hit["label"]}
            joined.add(hit["fragment_id"])
        yield f"cue/{key}", start, end, excerpt, matches

    # Only a sampled observation at the same tick can corroborate screen text.
    for hit in screen:
        if hit["fragment_id"] in joined:
            continue
        start = hit["start_ms"]
        idx = bisect_left(times, start)
        evidence = {"ocr": {"at": start, "score": hit["confidence"], "text": hit["label"]}}
        if idx < len(times) and times[idx] == start:
            used[idx] = 1
            evidence["frame"] = {"at": start, "score": ordered[idx][1]}
        yield f"ocr/{hit['fragment_id']}", start, hit["end_ms"], None, evidence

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


def supported(base, events, frames):
    """Give one vote per relevant channel at a shared instant. Preserve isolated events."""
    if not events:
        yield from base
        return

    rows = list(base)
    # A preview can extend several seconds around a frame. Only its measured tick counts.
    anchors = sorted(
        (matches.get("frame", matches.get("ocr", {})).get("at", a), i)
        for i, (_, a, _, _, matches) in enumerate(rows)
    )
    points = [a for a, _ in anchors]
    pending = []
    for event in events:
        a, b = event["start_ms"], event["end_ms"]
        left, right = bisect_left(points, a), bisect_left(points, b)
        if left == right:
            pending.append(event)
            continue
        for _, idx in anchors[left:right]:
            add_signal(rows[idx][-1], event)
    yield from rows

    # No matching cue or representative frame. Resolve an independent event against
    # the complete frame index, including samples suppressed by visual diversity.
    ordered = sorted(frames)
    times = [at for at, _ in ordered]
    pending.sort(key=lambda e: (e["end_ms"], e["start_ms"], str(e["fragment_id"])))
    while pending:
        first = pending.pop(0)
        start, end = first["start_ms"], first["end_ms"]
        matches: dict = {}
        add_signal(matches, first)
        # Intersect before selecting a frame. Do not bridge disconnected events via a long turn.
        following = []
        for event in pending:
            if event["start_ms"] < end and event["kind"] not in matches:
                start = max(start, event["start_ms"])
                add_signal(matches, event)
            else:
                following.append(event)
        pending = following
        left, right = bisect_left(times, start), bisect_left(times, end)
        if left < right:
            at, value = max(ordered[left:right], key=lambda h: h[1])
            matches["frame"] = {"at": at, "score": value}
        yield f"{first['kind']}/{first['fragment_id']}", first["start_ms"], end, None, matches


def add_signal(matches, event):
    kind = event["kind"]
    # A reviewed name is an exact label match, not a speaker verification probability.
    value = event["confidence"] if kind in ("object", "sound") else 1.0
    if kind not in matches or value > matches[kind]["score"]:
        matches[kind] = {
            "at": event["start_ms"],
            "end_ms": event["end_ms"],
            "text": event["label"],
            "fragment_id": event["fragment_id"],
            "score": value,
        }


def shared_peaks(frames, observed, start, end):
    """Retain distinct moments in a long shared interval without adjacent duplicates."""
    peaks: list[tuple[int, float]] = []
    for at, value in sorted(frames, key=lambda sample: -sample[1]):
        if value <= 0:
            break
        if at in observed and all(abs(at - tick) >= 3000 for tick, _ in peaks):
            peaks.append((at, value))
            if len(peaks) == 6:
                break
    peaks.sort()
    for i, (at, value) in enumerate(peaks):
        left = (peaks[i - 1][0] + at) // 2 if i else start
        right = (at + peaks[i + 1][0]) // 2 if i + 1 < len(peaks) else end
        yield left, right, at, value


def named_moments(person, events, frames, cues, texts):
    ordered = sorted(frames)
    times = [at for at, _ in ordered]
    dense = {key: value for _, value, key in texts}
    other = [event for event in events if event["kind"] not in people.ROLES]
    covered: set = set()
    for start, end, tracks, cue in people.windows(person, events, cues):
        # Suppress a shorter version only after the pair has satisfied all
        # requested conditions. Another caption in the same turn can be off camera.
        faces = tracks[0].get("faces")
        observed = tracks[0].get("observed")
        evidence = [(t["fragment_id"], cue.id if cue else None) for t in (faces or tracks)]
        if len(evidence) == 1 and evidence[0] in covered:
            continue
        matches: dict = {}
        uid = "person/" + "/".join(str(fragment) for fragment, _ in evidence)
        if faces:
            matches["face"] = {
                "at": start,
                "end_ms": end,
                "text": tracks[0]["label"],
                "faces": faces,
                "score": 1.0,
            }
        else:
            for event in tracks:
                add_signal(matches, event)
        if cue:
            uid = f"cue/{cue.id}/{uid}"
            matches["keyword"] = {"at": cue.start_ms, "score": 1.0}
            if cue.id in dense:
                matches["transcript"] = {"at": cue.start_ms, "score": dense[cue.id]}
        at = min(observed) if observed else start
        if person.visual:
            left, right = bisect_left(times, start), bisect_left(times, end)
            if faces:
                for a, b, tick, score in shared_peaks(ordered[left:right], observed, start, end):
                    signals = {
                        **matches,
                        "face": dict(matches["face"], at=tick, end_ms=b, weight=0.0),
                        "frame": {"at": tick, "score": score},
                    }
                    yield f"{uid}/frame/{tick}", a, b, cue.text if cue else None, signals
                continue
            at, value = max(
                (row for row in ordered[left:right] if observed is None or row[0] in observed),
                key=lambda row: row[1],
                default=(start, 0.0),
            )
            if value <= 0:
                continue
            matches["frame"] = {"at": at, "score": value}
            # All candidates passed the same label test. Chronological label
            # ranks must not outweigh stronger visual support for the action.
            for kind in people.ROLES.intersection(matches):
                matches[kind]["weight"] = 0.0
        if faces:
            matches["face"]["at"] = at
        for event in other:
            if event["start_ms"] <= at < event["end_ms"]:
                add_signal(matches, event)
        covered.update(evidence)
        yield uid, start, end, cue.text if cue else None, matches


def combine(
    sources,
    limit=12,
    *,
    literal=(),
    require_overlap=False,
    screen=(),
    events=(),
    focus=frozenset(),
    weights=None,
    person=None,
):
    groups: dict[str, dict] = {}
    ranks: dict[str, list] = defaultdict(list)
    keywords: dict[object, list] = defaultdict(list)
    for hit in literal:
        keywords[hit["video_id"]].append(hit)
    visible: dict[object, list] = defaultdict(list)
    for row in screen:
        visible[row["video_id"]].append(row)
    tracks: dict[object, list] = defaultdict(list)
    if not require_overlap:
        for event in events:
            tracks[event["video_id"]].append(event)
    for video, title, duration, cues, frames, texts in sources:
        languages = {str(getattr(c, "id", c.start_ms)): getattr(c, "language", None) for c in cues}
        for hit in keywords[video]:
            if hit.get("language"):
                languages[str(hit.get("id", hit["start_ms"]))] = hit["language"]
        if person:
            rows = named_moments(person, tracks[video], frames, cues, texts)
        else:
            base = moments(cues, frames, texts, keywords[video], duration, visible[video])
            rows = supported(base, tracks[video], frames)
        for uid, start, end, excerpt, matches in rows:
            # Keep signed observations available for auditing a real match,
            # but never fill the page with zero-vote nearest neighbours.
            if not any(signal["score"] > 0 for signal in matches.values()):
                continue
            aligned = "frame" in matches and matches["frame"]["score"] > 0 and len(matches) > 1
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
                "cue_id": uid.split("/", 2)[1] if uid.startswith("cue/") else None,
                "id": key,
                "alignment": "overlap" if aligned else "single",
            }
            if uid.startswith("frame/"):
                # Preserve the default preview for older players. The observation
                # itself is a single sample, even when a track supports it.
                at = matches["frame"]["at"]
                groups[key].update(start_ms=at, match_end_ms=at, clip_start_ms=start)
            if language := languages.get(groups[key]["cue_id"]):
                groups[key]["language"] = language
            for channel, match in matches.items():
                # Use the same precision and stable source order as frame_candidates.
                # Otherwise ONNX batch-size noise reverses the two result lists.
                value = match["score"]
                if channel == "frame" and not require_overlap:
                    value = round(value, 4)
                if person and channel in people.ROLES and people.ROLES <= matches.keys():
                    # Otherwise chronology alone can push a dual match off the shortlist.
                    value += 1
                ranks[channel].append((value, key))
    rankings = {
        k: [key for _, key in sorted(hits, key=lambda h: -h[0])] for k, hits in ranks.items()
    }
    # Equal literal scores have no meaningful order. In a constrained query all
    # candidates satisfy the phrase, so rank by visual similarity alone.
    if require_overlap:
        rankings = {"frame": rankings.get("frame", [])}
    # Stay neutral if a requested modality has no usable evidence in this scope.
    focused = not require_overlap and any(
        value > 0 for channel in focus for value, _ in ranks.get(channel, ())
    )
    for channel, keys in rankings.items():
        for rank, key in enumerate(keys, 1):
            signal = groups[key]["matches"][channel]
            signal["rank"] = rank
            if focused:
                weight_value = (weights or {}).get(channel, 1.0 if channel in focus else 0.35)
                if weight_value != 1:
                    signal["weight"] = weight_value

    def weight(channel, key):
        return vote_weight(groups[key]["matches"], channel)

    # Never let source or channel variety displace better-supported evidence.
    # The original fusion order remains the tie-break within each level.
    levels: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for key, score in rrf(rankings, weight=weight):
        confidence, _ = combined_basis(groups[key]["matches"], require_overlap)
        levels[confidence].append((key, score))
    selected: list[tuple[str, float]] = []
    for confidence in sorted(levels, reverse=True):
        remaining = limit - len(selected)
        if remaining <= 0:
            break
        tier = levels[confidence]
        if len(tier) > remaining and not require_overlap:
            tier = diverse(tier, groups, rankings, remaining)
        selected.extend(tier[:remaining])
    return [dict(groups[key], rank_score=value) for key, value in selected]


def diverse(fused, groups, rankings, limit):
    # When truncating, keep the overall winner and the best evidence from
    # each channel. Caption-dense recordings otherwise bury silent footage.
    scores = dict(fused)
    order = {fused[0][0]: None}
    for channel in (
        "frame",
        "ocr",
        "object",
        "sound",
        "face",
        "voice",
        "mask",
        "keyword",
        "transcript",
    ):
        for key in rankings.get(channel, ()):
            # A hard filter has no ranking vote. Promoting its first
            # chronological hit can silently evict a stronger scene.
            if key in scores and vote_weight(groups[key]["matches"], channel) > 0:
                order[key] = None
                break
    # A high-scoring frame inside a caption competes in two lists. Reserve
    # the strongest independent visual moment too, even for near-tied frames.
    for key in rankings.get("frame", []):
        if key in scores and len(groups[key]["matches"]) == 1:
            order[key] = None
            break
    # Give different recordings an opportunity before filling the page with
    # further hits from the same source. Preserve reciprocal rank within tiers.
    seen = {groups[key]["video_id"] for key in order}
    for key, _ in fused:
        if len(order) >= min(limit, 8):
            break
        video = groups[key]["video_id"]
        if video not in seen:
            order[key] = None
            seen.add(video)
    for key, _ in fused:
        if len(order) >= limit:
            break
        order[key] = None
    return [(key, scores[key]) for key in list(order)[:limit]]
