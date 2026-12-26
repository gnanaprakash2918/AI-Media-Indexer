from dataclasses import dataclass, field
from statistics import median

import numpy as np

from .decode import frames


def guards(duration_ms):
    return range(0, duration_ms, 5000)


@dataclass
class SampleReport:
    guards: list = field(default_factory=list)
    extra: list = field(default_factory=list)
    decoded: int = 0
    inspected: int = 0
    over_budget: int = 0
    complete_for_absence: bool = False


def select(candidates, report):
    if not candidates:
        return
    pivot = median(v for v, _ in candidates)
    threshold = max(4, pivot + 3 * median(abs(v - pivot) for v, _ in candidates))
    ranked = sorted((v, t) for v, t in candidates if v >= threshold)
    report.over_budget += max(0, len(ranked) - 12)
    report.extra.extend(sorted(time for _, time in ranked[-12:]))


def sample(path, duration_ms):
    report = SampleReport()
    previous = None
    target = guard = minute = 0
    candidates: list[tuple[float, object]] = []
    for time, frame in frames(path, 0, duration_ms, allowed=(0, duration_ms)):
        report.decoded += 1
        while guard <= time:
            report.guards.append((guard, time))
            guard += 5000
        if time < target:
            continue
        if time // 60000 != minute:
            select(candidates, report)
            candidates = []
            minute = time // 60000
        target = (time // 250 + 1) * 250
        report.inspected += 1
        grid = frame.reformat(width=48, height=27, format="gray").to_ndarray().astype(np.int16)
        if previous is not None:
            delta = np.abs(previous - grid)
            candidates.append((float(delta.mean() + delta.max() / 8), time))
        previous = grid
    select(candidates, report)
    return report
