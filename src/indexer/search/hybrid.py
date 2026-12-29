"""Spend review slots on distinct events while retaining the original evidence."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from statistics import fmean
from uuid import UUID

from indexer.search.fuse import rrf
from indexer.search.timeline import Timeline

MAX_STEP_MS = 600
MAX_SPAN_MS = 2 * MAX_STEP_MS
CLOSE_SCORE = 0.035


def valid_window(ticks, anchor, span):
    return (
        len(ticks) == 3
        and anchor in ticks
        and span[0] <= ticks[0] < ticks[-1] < span[1]
        and all(100 <= b - a <= MAX_STEP_MS for a, b in pairwise(ticks))
    )


def motion_window(frames, anchor, span):
    """Choose three measured views of one local peak, including the original anchor."""
    scores = {
        ms: value
        for ms, value in frames
        if span[0] <= ms < span[1] and abs(ms - anchor) <= MAX_SPAN_MS
    }
    peak = scores.get(anchor, 0)
    if peak <= 0:
        return None
    # Use the same prominence floor as visual_breaks. Do not bridge a valley
    # between otherwise similar frames from two separate appearances.
    floor = max(0.0, peak - max(CLOSE_SCORE, 0.15 * peak))
    nearby: list[int] = []
    for ms in sorted(scores):
        if scores[ms] <= floor:
            if ms > anchor:
                break
            nearby.clear()
        elif ms != anchor:
            nearby.append(ms)

    def quality(ticks):
        a, b, c = ticks
        return b == anchor, min(b - a, c - b), c - a, min(scores[t] for t in ticks)

    triples = (tuple(sorted((a, anchor, b))) for a, b in combinations(nearby, 2))
    return max((t for t in triples if valid_window(t, anchor, span)), key=quality, default=None)


@dataclass(frozen=True, slots=True)
class Peak:
    video: UUID
    title: str
    duration: int
    at: int
    score: float
    pooled: float


@dataclass
class ReviewIndex:
    timelines: dict[UUID, Timeline]
    peaks: dict[str, Peak]
    observations: dict[UUID, list[tuple[int, float]]] = field(default_factory=dict)

    def locate(self, video, at):
        timeline = self.timelines.get(video)
        return timeline.at(at) if timeline else None

    def inspect(self, choices, hits):
        """Zoom into shortlisted events. Read each selected recording's scores once."""

        def neighbors(at):
            index = at // MAX_SPAN_MS
            return range(index - 1, index + 2)

        buckets: dict[tuple[UUID, int], list[tuple[int, float]]] = {
            (video, bucket): []
            for (video, at), _ in choices
            if self.locate(video, at)
            for bucket in neighbors(at)
        }
        for video in {video for video, _ in buckets}:
            for ms, value in self.observations.get(video, ()):
                group = buckets.get((video, ms // MAX_SPAN_MS))
                if group is not None:
                    group.append((ms, value))

        windows = {}
        scores = {}
        for key, peak in choices:
            video, at = key
            scores[key] = peak.score if peak else hits[key]["score"]
            scene = self.locate(video, at)
            if scene:
                local = (p for i in neighbors(at) for p in buckets[video, i])
                ticks = motion_window(local, at, (scene.start, scene.end))
                if ticks:
                    windows[key] = ticks
        # Retain the Fast winner. Break close ties for the remaining review
        # slots only. Sustained similarity cannot establish that motion occurred.
        ordered = choices.copy()
        for i in range(2, len(ordered)):
            key = ordered[i][0]
            if key not in windows:
                continue
            j = i
            while j > 1:
                previous = ordered[j - 1][0]
                if previous in windows or abs(scores[previous] - scores[key]) > CLOSE_SCORE:
                    break
                j -= 1
            if j != i:
                ordered.insert(j, ordered.pop(i))
        return ordered, windows

    def choose(self, hits, budget, fused):
        """Return measured ticks. The review rank is never a confidence score."""
        if not self.peaks or not hits:
            return []
        representatives: dict[str, tuple[UUID, int]] = {}
        scores = {k: (p.score, p.pooled) for k, p in self.peaks.items()}
        for (video, at), hit in hits.items():
            scene = self.locate(video, at)
            # A recording without a complete hierarchy still competes at its
            # original sampled ticks, including in a mixed library.
            key = str(scene.id) if scene else f"{video}/{at}"
            scores.setdefault(key, (hit["score"], hit["score"]))
            representatives.setdefault(key, (video, at))
        by_peak = sorted(scores, key=lambda k: -scores[k][0])
        by_summary = sorted(scores, key=lambda k: -scores[k][1])
        # The first pass never compared suppressed events. Reorder just the
        # slots it observed, leaving the other peaks at their measured ranks.
        observed = iter(representatives)
        joint = [next(observed) if k in representatives else k for k in by_peak]
        ranked = rrf(
            {
                "multimodal": joint,
                "peak": by_peak,
                "summary": by_summary,
            }
        )
        winner = next(iter(representatives))
        selected = [winner, *(key for key, _ in ranked if key != winner)][:budget]
        result: list[tuple[tuple[UUID, int], Peak | None]] = []
        for key in selected[1:]:
            # Keep the exact multimodal anchor. Never transfer a cue or
            # a track label to another sample in the same event.
            if representatives.get(key) in fused or key not in self.peaks:
                result.append((representatives[key], None))
            else:
                peak = self.peaks[key]
                result.append(((peak.video, peak.at), peak))
        return result


def review_index(sources, outlines):
    """Use all compatible frame scores. A pooled score can never become a citation."""
    peaks = {}
    observations = {}
    for video, title, duration, _, frames, _ in sources:
        timeline = outlines.get(video)
        if not timeline:
            continue
        observations[video] = frames
        best: dict = {}
        keys: dict = defaultdict(list)
        for at, value in frames:
            scene = timeline.at(at)
            if scene is None or not 0 <= at < duration:
                continue
            if at in scene.keys:
                keys[scene].append(value)
            if scene not in best or value > best[scene][1]:
                best[scene] = at, value
        for scene, (at, value) in best.items():
            if round(value, 4) > 0:
                # The mean of dot products equals the query's dot product
                # with the centroid. Never mix incompatible encoder spaces.
                pooled = fmean(keys[scene]) if keys[scene] else value
                peaks[str(scene.id)] = Peak(video, title, duration, at, value, pooled)
    return ReviewIndex(outlines, peaks, observations)
