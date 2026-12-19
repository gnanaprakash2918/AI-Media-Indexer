"""Find ordered evidence pairs, keeping the strongest valid predecessor per event."""

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Event:
    start: int
    end: int
    score: float
    revision: str
    label: str = ""

    def __post_init__(self):
        if not 0 <= self.start < self.end or not -1.001 <= self.score <= 1.001:
            raise ValueError("Invalid sequence observation")


def ordered_pairs(first, second, gap):
    left = iter(sorted(first, key=lambda x: x.end))
    pending = next(left, None)
    active: dict[str, deque[Event]] = defaultdict(deque)
    for target in sorted(second, key=lambda x: x.start):
        while pending and pending.end <= target.start:
            queue = active[pending.revision]
            while queue and queue[-1].score <= pending.score:
                queue.pop()
            queue.append(pending)
            pending = next(left, None)
        queue = active[target.revision]
        while queue and queue[0].end < target.start - gap:
            queue.popleft()
        if queue:
            yield queue[0], target


def frame_events(revision, scores):
    steps: list[list[Event]] = [[], []]
    for ms, values in scores:
        # With two descriptions, a candidate must favor its own step. A tie
        # supplies no evidence about which direction the change took.
        for i, value in enumerate(values):
            if len(values) == 1 or value > values[1 - i]:
                steps[i].append(Event(ms, ms + 1, float(value), revision))
    return steps
