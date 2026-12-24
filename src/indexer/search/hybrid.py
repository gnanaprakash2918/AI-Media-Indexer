"""Spend review slots on distinct events while retaining the original evidence."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from uuid import UUID

from indexer.search.fuse import rrf
from indexer.search.timeline import Timeline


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

    def locate(self, video, at):
        timeline = self.timelines.get(video)
        return timeline.at(at) if timeline else None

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
    for video, title, duration, _, frames, _ in sources:
        timeline = outlines.get(video)
        if not timeline:
            continue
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
    return ReviewIndex(outlines, peaks)
