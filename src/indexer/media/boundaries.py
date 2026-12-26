"""Bounded, deterministic event selection on the indexed presentation clock."""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from statistics import median
from uuid import uuid5

import numpy as np

from indexer.providers.local import unpack

VERSION = "timeline-v1"
LEVELS = ("chapter", "event", "keyframe")


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    frames: tuple[int, ...]
    cut: bool


def keyframes(samples):
    """Keep peak visual change, then the most dissimilar remaining samples."""
    if not samples:
        return ()
    peak = max(range(len(samples)), key=lambda i: samples[i][2])
    if len(samples) == 1:
        return (samples[0][0],)
    matrix = np.stack([v for _, v, _ in samples])
    chosen = [peak]
    distances = np.full(len(samples), np.inf)
    while len(chosen) < 4:
        gap = 1 - np.einsum("ij,j->i", matrix, matrix[chosen[-1]])
        np.minimum(distances, gap, out=distances)
        best = int(np.argmax(distances))
        if distances[best] < 0.03:
            break
        chosen.append(best)
    return tuple(sorted(samples[i][0] for i in chosen))


def samples(batches, duration):
    prior = None
    previous = -1
    recent: deque[tuple[int, float]] = deque()
    for times, raw in batches:
        for ms, vector in zip(times, unpack(raw, len(times)), strict=True):
            if ms < previous or ms < 0 or ms >= duration:
                raise ValueError("Invalid sample clock")
            if ms == previous:
                continue
            distance = max(0.0, 1 - float(vector @ prior)) if prior is not None else 0.0
            while recent and recent[0][0] < ms - 60000:
                recent.popleft()
            # Hard cuts still inform the next window, but need no adaptive threshold.
            cut = distance >= 0.32
            if not cut and distance >= 0.055:
                mid = median(x[1] for x in recent) if recent else 0.0
                mad = median(abs(x[1] - mid) for x in recent) if recent else 0.0
                cut = distance > mid + 3 * mad
            recent.append((ms, distance))
            yield ms, vector, distance, cut
            prior, previous = vector, ms


def events(duration, batches, cues, cuts=frozenset()):
    """Preserve hard changes, use subtitle pauses, cap active windows at 30 seconds."""
    if duration <= 0:
        raise ValueError("Missing duration")
    pauses = []
    through = -1000
    for a, b in sorted(cues):
        if 0 < a < duration and a - through >= 500:
            pauses.append(a)
        through = max(through, b)
    pauses.append(duration)
    frames = iter(samples(batches, duration))
    sample = next(frames, None)
    start = 0
    boundary = False
    group: list[tuple[int, np.ndarray, float]] = []
    for edge in pauses:
        while True:
            tick = min(start + 30000, edge, sample[0] if sample is not None else duration)
            change = sample is not None and tick == sample[0] and (sample[3] or tick in cuts)
            if tick > start and (
                tick == duration
                or change
                or tick - start >= 30000
                or (tick == edge and tick - start >= 2000)
            ):
                yield Event(start, tick, keyframes(group), boundary)
                start, boundary, group = tick, change, []
            if sample is not None and sample[0] == tick:
                group.append(sample[:3])
                sample = next(frames, None)
            if tick == edge:
                break


def hierarchy(revision, duration, batches, cues, space, cuts=frozenset()):
    version = VERSION + "/" + space

    def part(level, start, end, parent=None):
        return {
            "id": uuid5(revision, f"{version}/{level}/{start}/{end}"),
            "revision_id": revision,
            "level": level,
            "start_ms": start,
            "end_ms": end,
            "parent_id": parent,
            "continuity_id": "presentation-ms",
            "start_pts": start,
            "end_pts": end,
            "segmentation_version": version,
        }

    def chapter(group):
        root = part("chapter", group[0].start, group[-1].end)
        yield root
        for item in group:
            event = part("event", item.start, item.end, root["id"])
            yield event
            for ms in item.frames:
                yield part("keyframe", ms, ms + 1, event["id"])

    pending: list[Event] = []
    for item in events(duration, batches, cues, cuts):
        if pending and (
            (item.cut and item.start - pending[0].start >= 180000)
            or item.end - pending[0].start > 300000
        ):
            yield from chapter(pending)
            pending = []
        pending.append(item)
    if pending:
        yield from chapter(pending)


def regroup(chapter, source, edges, times):
    # Keep stable IDs for untouched intervals and reassign every keyframe on
    # the half-open clock. Human cuts do not manufacture frame observations.
    ids = {(item["start_ms"], item["end_ms"]): item["id"] for item in source}
    result = []
    for a, b in pairwise([chapter.start_ms, *edges, chapter.end_ms]):
        result.append(
            {
                "id": ids.get((a, b)) or uuid5(chapter.id, f"{a}/{b}"),
                "start_ms": a,
                "end_ms": b,
                "keyframes": times[bisect_left(times, a) : bisect_left(times, b)],
                "excerpt": None,
            }
        )
    return result
