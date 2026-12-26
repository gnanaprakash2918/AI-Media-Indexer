from math import isfinite
from uuid import NAMESPACE_URL, uuid5

MAX_TRACK_GAP_MS = 250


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
        self.velocity: dict[str, tuple[float, float]] = {}
        self.counter = 0
        self.last: float | None = None

    def similarity(self, key, box, old, elapsed):
        direct = iou(box, old)
        if key not in self.velocity or direct >= 0.7:
            return direct
        vx, vy = self.velocity[key]
        dx, dy = vx * elapsed, vy * elapsed
        x, y, r, b = old
        # Motion is only a short-lived association hint. Never publish a
        # predicted box, bridge a detection gap, or follow a large jump.
        if abs(dx) > r - x or abs(dy) > b - y:
            return direct
        predicted = iou(box, (x + dx, y + dy, r + dx, b + dy))
        if predicted < 0.52:
            return direct
        return max(direct, 0.8 * predicted + 0.2 * direct)

    def update(self, seconds, detections, cut=False):
        if not isfinite(seconds) or self.last is not None and seconds <= self.last:
            raise ValueError("Unordered frame")
        elapsed = seconds - self.last if self.last is not None else 0
        # Exact 250 ms gaps occur at 12 fps. Subtracting the rounded source
        # clocks (e.g. 0.667 - 0.417) can overshoot by a fraction of a ns.
        if cut or elapsed > MAX_TRACK_GAP_MS / 1000 + 1e-9:
            self.previous.clear()
            self.velocity.clear()
        assignments: list[str | None] = []
        for i, (category, box) in enumerate(detections):
            validate_box(box)
            scores = sorted(
                (
                    (self.similarity(key, box, old, elapsed), key)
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
        current = {key: item for key, item in zip(result, detections, strict=True) if key}
        motion = {}
        for key, (label, box) in current.items():
            if label == "face" and key in self.previous and elapsed > 0:
                _, previous = self.previous[key]
                vx, vy = (
                    (box[i] + box[i + 2] - previous[i] - previous[i + 2]) / (2 * elapsed)
                    for i in (0, 1)
                )
                motion[key] = (vx, vy)
        self.velocity = motion
        self.previous = current
        self.last = seconds
        return result
