"""Fuse independent rankings only at overlapping times in the same recording."""

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from heapq import heappop, heappush

from indexer.search import people
from indexer.search.explain import combined_basis
from indexer.search.fuse import rrf, vote_weight
from indexer.search.parse import FRAGMENT


def visual_breaks(frames, timeline=None):
    """Separate indexed scenes and recover pronounced dips inside a scene.

    A drop alone is insufficient. Wait for recovery on the other side before
    separating two peaks. These divisions group samples, never assert duration.
    """
    edges = []
    starts = timeline.starts if timeline else ()
    previous = None
    high = low = 0.0
    trough = 0
    for at, score in sorted(frames):
        scene = bisect_right(starts, at)
        if previous != scene:
            if previous is not None:
                edges.append(at)
            previous = scene
            high = low = score
            trough = at
            continue
        if score <= low:
            low, trough = score, at
            continue
        # Require both absolute and relative prominence. Small changes from
        # quantization or steady motion should not fragment a plateau.
        weaker = min(high, score)
        if weaker > 0 and weaker - low >= max(0.035, 0.15 * weaker):
            edges.append(trough + 1)
            high = low = score
            trough = at
        elif score >= high:
            high = low = score
            trough = at
    return edges


def distinct_frames(ranked, spacing=4000, *, edges=()):
    """Suppress nearby samples only within the same visual event."""
    selected: dict[tuple[int, int], int] = {}
    for at, score in ranked:
        if score <= 0:
            break
        slot = at // spacing
        region = bisect_right(edges, at)
        if any(
            abs(at - selected[region, i]) < spacing
            for i in (slot - 1, slot, slot + 1)
            if (region, i) in selected
        ):
            continue
        selected[region, slot] = at
        yield at, score


def spread_frames(ranked, *, similarity, event, event_count=None, limit=None):
    """Merge event leaders with near-tied repeats in one pass over descending scores.

    Repeats stay in order and retain their original evidence. The discount
    is monotone, so only the oldest deferred frame needs to be compared.
    """
    seen = set()
    pending: deque = deque()
    remaining = iter(ranked)
    for row in remaining:
        value = similarity(row)
        while pending and pending[0][0] >= value:
            yield pending.popleft()[1]
        region = event(row)
        if region in seen and value > 0:
            # Later repeats can never outrank these earlier ones on this page.
            if limit is None or len(pending) < limit:
                pending.append((value - min(0.004, 0.02 * value), row))
        else:
            seen.add(region)
            yield row
            if len(seen) == event_count:
                # All remaining rows are repeats in their original order.
                break
    for _, row in pending:
        yield row
    yield from remaining


def moments(cues, frames, texts, keywords, duration, screen, *, edges=(), paired=False):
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
        kind = "bm25" if hit.get("bm25") else "keyword"
        spans.setdefault(key, (at, end, excerpt, {}))[3][kind] = {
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
        if paired:
            # Every peak has to pass the original half-open cue constraint.
            # Do not credit the same words to any other visual occurrence.
            ranked = sorted(ordered[left:right], key=lambda pair: -pair[1])
            for tick, score in distinct_frames(ranked, edges=edges):
                signals = {k: dict(v) for k, v in matches.items()}
                signals["frame"] = {"at": tick, "score": score}
                yield f"cue/{key}/frame/{tick}", start, end, excerpt, signals
            continue
        at = start
        if left < right:
            # Endpoints are exclusive. A nearby scene is never evidence for this cue.
            at, value = max(ordered[left:right], key=lambda pair: pair[1])
            matches["frame"] = {"at": at, "score": value}
            # One long caption is one vote. Leave other scenes and distant
            # samples discoverable as independent visual evidence.
            region = bisect_right(edges, at)
            lo = max(at - 3999, edges[region - 1] if region else start)
            hi = min(at + 4000, edges[region] if region < len(edges) else end)
            a, b = bisect_left(times, lo, left, right), bisect_left(times, hi, left, right)
            used[a:b] = bytes([1]) * (b - a)
        if at in signs:
            hit = signs[at]
            matches["ocr"] = {"at": at, "score": hit["confidence"], "text": hit["label"]}
            joined.add(hit["fragment_id"])
        yield f"cue/{key}", start, end, excerpt, matches

    if paired:
        return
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
    remaining = (row for i, row in enumerate(ordered) if not used[i] and 0 <= row[0] < duration)
    for at, value in distinct_frames(sorted(remaining, key=lambda row: -row[1]), edges=edges):
        yield (
            f"frame/{at}",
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
    if not pending:
        return

    # No matching cue or representative frame. Resolve an independent event against
    # the complete frame index, including samples suppressed by visual diversity.
    ordered = sorted(frames)
    times = [at for at, _ in ordered]
    pending.sort(key=lambda e: (e["end_ms"], e["start_ms"], str(e["fragment_id"])))
    # Ends advance monotonically. Each event becomes eligible once, and its
    # index encodes the original stable selection order within and across channels.
    waiting = sorted(range(len(pending)), key=lambda i: pending[i]["start_ms"], reverse=True)
    active: dict[str, list[int]] = defaultdict(list)
    used = bytearray(len(pending))
    for i, first in enumerate(pending):
        if used[i]:
            continue
        start, end = first["start_ms"], first["end_ms"]
        while waiting and pending[waiting[-1]]["start_ms"] < end:
            j = waiting.pop()
            heappush(active[pending[j]["kind"]], j)
        # All eligible intervals overlap just before the earliest remaining end.
        # Intersect before selecting a frame to avoid bridging disjoint events.
        matches: dict = {}
        for j in sorted(heappop(heap) for heap in active.values() if heap):
            used[j] = 1
            event = pending[j]
            start = max(start, event["start_ms"])
            add_signal(matches, event)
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


def named_peaks(frames, observed, start, end, edges=(), *, review_motion=False):
    """Give a checkable peak priority over an isolated frame in its own window."""
    eligible = [row for row in frames if observed is None or row[0] in observed]
    ready = set()
    if review_motion and observed:
        times = sorted(t for t in observed if start <= t < end)
        for at, value in eligible:
            left, right = bisect_left(times, at - 1200), bisect_right(times, at + 1200)
            if value > 0 and right - left >= 3:
                ready.add(at)
    # distinct_frames expects positive scores first, including across tiers.
    ranked = sorted(
        (row for row in eligible if row[1] > 0),
        key=lambda row: (row[0] not in ready, -row[1]),
    )
    peaks = sorted(distinct_frames(ranked, spacing=3000, edges=edges))
    for i, (at, value) in enumerate(peaks):
        left = (peaks[i - 1][0] + at + 1) // 2 if i else start
        right = (at + peaks[i + 1][0] + 1) // 2 if i + 1 < len(peaks) else end
        if at in ready:
            # Neighbor suppression partitions the result list, not the face
            # observations. Preserve context without extending past the track.
            left, right = max(start, at - 1200), min(end, at + 1201)
        yield left, right, at, value, at in ready


def named_moments(person, events, frames, cues, texts, edges=(), *, review_motion=False):
    ordered = sorted(frames)
    times = [at for at, _ in ordered]
    dense = {key: value for _, value, key in texts}
    other = [event for event in events if event["kind"] not in people.ROLES]
    covered: set = set()
    related: set = set()
    for start, end, tracks, cue in people.windows(
        person, events, cues, semantic=dense, related=related
    ):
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
            if not person.quoted:
                # An exact alias constrains the turn. It gives no evidence of the topic.
                for kind in people.ROLES.intersection(matches):
                    matches[kind]["weight"] = 0.0
            if cue.id not in related:
                matches["keyword"] = {"at": cue.start_ms, "score": 1.0}
            if cue.id in dense:
                matches["transcript"] = {"at": cue.start_ms, "score": dense[cue.id]}
        if person.visual:
            left, right = bisect_left(times, start), bisect_left(times, end)
            # Every peak passed these hard constraints. A tie between identical
            # label or word matches should not become a vote for the earliest.
            for kind in (people.ROLES | {"keyword"}).intersection(matches):
                matches[kind]["weight"] = 0.0
            for a, b, tick, score, ready in named_peaks(
                ordered[left:right], observed, start, end, edges, review_motion=review_motion
            ):
                signals = {key: dict(value) for key, value in matches.items()}
                signals["frame"] = {"at": tick, "score": score}
                if review_motion and ready:
                    signals["frame"]["_reviewable"] = True
                if faces:
                    signals["face"].update(at=tick, end_ms=b)
                else:
                    for event in other:
                        if event["start_ms"] <= tick < event["end_ms"]:
                            add_signal(signals, event)
                yield f"{uid}/frame/{tick}", a, b, cue.text if cue else None, signals
            continue
        at = min(observed) if observed else start
        if faces:
            matches["face"]["at"] = at
        if not person.topic:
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
    divisions=None,
    review_motion=False,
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
        edges = divisions[video] if divisions and video in divisions else visual_breaks(frames)
        languages = {str(getattr(c, "id", c.start_ms)): getattr(c, "language", None) for c in cues}
        for hit in keywords[video]:
            if hit.get("language"):
                languages[str(hit.get("id", hit["start_ms"]))] = hit["language"]
        if person:
            rows = named_moments(
                person, tracks[video], frames, cues, texts, edges, review_motion=review_motion
            )
        else:
            base = moments(
                cues,
                frames,
                texts,
                keywords[video],
                duration,
                visible[video],
                edges=edges,
                paired=require_overlap,
            )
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
            if "frame" in matches:
                groups[key]["visual_group"] = bisect_right(edges, matches["frame"]["at"])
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
    rankings = {}
    for channel, hits in ranks.items():
        hits.sort(key=lambda h: -h[0])
        ordered = hits
        if channel == "frame":
            ordered = spread_frames(
                hits,
                similarity=lambda h: h[0],
                event=lambda h: (groups[h[1]]["video_id"], groups[h[1]]["visual_group"]),
            )
        rankings[channel] = [key for _, key in ordered]
    # Equal literal scores have no meaningful order. In a constrained query all
    # candidates satisfy the phrase, so rank by visual similarity alone.
    if require_overlap:
        rankings = {"frame": rankings.get("frame", [])}
    # Stay neutral if a requested modality has no usable evidence in this scope.
    focused = not require_overlap and any(
        value > 0 for channel in focus for value, _ in ranks.get(channel, ())
    )
    peak_frame = max((score for score, _ in ranks.get("frame", ())), default=0)
    for channel, keys in rankings.items():
        for rank, key in enumerate(keys, 1):
            signal = groups[key]["matches"][channel]
            signal["rank"] = rank
            if focused:
                weight_value = (weights or {}).get(channel, 1.0 if channel in focus else 0.35)
                if (
                    channel in ("object", "mask")
                    and channel in focus
                    and weight_value < 1
                    and peak_frame > 0
                    and (frame := groups[key]["matches"].get("frame"))
                ):
                    # A class-only detection on a weak frame should not overwhelm
                    # a strong match to the complete scene. Compare within this query.
                    weight_value *= max(0, round(frame["score"], 4)) / peak_frame
                if weight_value != 1:
                    signal["weight"] = weight_value
            if channel == "keyword" and signal["score"] == FRAGMENT:
                signal["weight"] = signal.get("weight", 1.0) * FRAGMENT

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
        if limit is None:
            selected.extend(levels[confidence])
            continue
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
        "bm25",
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
