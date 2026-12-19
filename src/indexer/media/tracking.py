from math import isfinite
from uuid import NAMESPACE_URL, uuid5


def validate_box(box):
    x, y, r, b = box
    if not 0 <= x < r <= 1 or not 0 <= y < b <= 1:
        raise ValueError("Invalid source box")
    return box


def iou(a, b):
    x, y, r, d = a
    w, h, s, t = b
    overlap = max(0, min(r, s) - max(x, w)) * max(0, min(d, t) - max(y, h))
    return overlap / ((r - x) * (d - y) + (s - w) * (t - h) - overlap)


class Tracker:
    def __init__(self, namespace):
        self.namespace = namespace
        self.previous: dict[str, tuple] = {}
        self.counter = 0
        self.last: float | None = None

    def update(self, seconds, detections, cut=False):
        if not isfinite(seconds) or self.last is not None and seconds <= self.last:
            raise ValueError("Unordered frame")
        if cut or self.last is not None and seconds - self.last > 0.25:
            self.previous.clear()
        assignments: list[str | None] = []
        for i, (category, box) in enumerate(detections):
            validate_box(box)
            scores = sorted(
                (
                    (iou(box, old), key)
                    for key, (label, old) in self.previous.items()
                    if category == label
                ),
                reverse=True,
            )
            if any(
                j != i and category == label and iou(box, other) > 0.75
                for j, (label, other) in enumerate(detections)
            ):
                assignments.append(None)
            elif scores and scores[0][0] >= 0.3:
                score, track = scores[0]
                ambiguous = len(scores) > 1 and score - scores[1][0] < 0.15
                assignments.append(None if ambiguous else track)
            else:
                self.counter += 1
                assignments.append(str(uuid5(NAMESPACE_URL, f"{self.namespace}/{self.counter}")))
        clashes = {key for key in assignments if assignments.count(key) > 1}
        result = [None if key in clashes else key for key in assignments]
        self.previous = {key: item for key, item in zip(result, detections, strict=True) if key}
        self.last = seconds
        return result
