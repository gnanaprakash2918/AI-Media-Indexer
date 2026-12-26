"""Exercise the installed detector and face encoder using altered views of the synthetic test avatar.

Run with .local/people/Scripts/python.exe -m tools.check_face_groups.
Roll and foreshortening in a flat fixture do not validate genuine profile accuracy.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from tools.local_tracks import faces
from tools.track_compare import automatic_faces, edge_model, group_observations
from tools.track_compare import faces as describe


def views():
    image = cv2.imread("apps/web/gpu/avatar.png")
    yield image
    background = np.max(cv2.absdiff(image, np.broadcast_to(image[0, 0], image.shape)), axis=2) < 8
    for angle, scale, color, gain in [
        (21, 0.90, (40, 120, 235), (1.0, 0.85, 0.68)),
        (-18, 0.78, (142, 35, 55), (0.75, 0.95, 1.0)),
        (10, 0.86, (175, 221, 80), (0.48, 0.52, 0.72)),
        (-30, 0.85, (88, 220, 110), (0.85, 0.95, 0.7)),
        (30, 0.62, (60, 80, 180), (0.4, 0.65, 0.85)),
    ]:
        view = np.clip(image * np.array(gain), 0, 255).astype(np.uint8)
        view[background] = color
        transform = cv2.getRotationMatrix2D((240, 180), angle, 0.95)
        transform[:, 2] += transform[:, 0] * 240 * (1 - scale)
        transform[:, 0] *= scale
        yield cv2.warpAffine(view, transform, (480, 360), borderValue=color)


def accessory_views():
    """Deterministic shadows, lens opacity, roll and foreshortening."""
    base = next(views())
    for left, right, theta, tint, thick in [
        (0.26, 1.0, 0, 0.0, 0),
        (1.0, 0.20, 0, 0.0, 0),
        (1.0, 1.0, 0, 0.05, 3),
        (0.8, 0.45, 0, 0.2, 4),
        (0.45, 0.85, 17, 0.15, 3),
        (0.75, 0.6, -14, 0.22, 4),
        (0.45, 0.9, 22, 0.20, 4),
        (0.75, 0.5, 0, 0.6, 4),
        (0.8, 0.9, 0, 0.85, 5),
        (0.3, 0.65, 26, 0.82, 5),
        (0.25, 0.72, -17, 0.70, 5),
        (0.5, 0.38, 30, 0.75, 4),
        (1.0, 0.15, 30, 0.75, 5),
    ]:
        im = base.copy()
        if thick:
            for x in (202, 278):
                layer = im.copy()
                cv2.ellipse(layer, (x, 158), (31, 21), 0, 0, 360, (30, 24, 27), -1)
                im = cv2.addWeighted(im, 1 - tint, layer, tint, 0)
                cv2.ellipse(im, (x, 158), (31, 21), 0, 0, 360, (36, 26, 28), thick)
            for a, b in [(144, 171), (233, 247), (309, 337)]:
                cv2.line(im, (a, 152), (b, 152), (36, 26, 28), thick)
        gain = left + (right - left) / (1 + np.exp(-(np.arange(480) - 235) / 17))
        im = np.clip(im * gain[None, :, None], 0, 255).astype(np.uint8)
        if theta:
            im = cv2.warpAffine(im, cv2.getRotationMatrix2D((240, 180), theta, 1), (480, 360))
        if tint >= 0.7:
            transform = cv2.getRotationMatrix2D((240, 180), 0, 1.0)
            transform[0, 0] = 0.68
            transform[0, 2] = 76.8
            im = cv2.warpAffine(im, transform, (480, 360))
        yield im


def verify_process(path, rows):
    """Exercise the JSON boundary used by the worker and the regrouping API."""
    payload = json.dumps([{**row, "spans": [(row["start_ms"], row["end_ms"])]} for row in rows])
    for flags in ([], ["--report"]):
        result = subprocess.run(
            [sys.executable, "-m", "tools.track_compare", "face", path, "automatic", *flags],
            input=payload,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        answer = json.loads(result.stdout)
        if flags and not (0 < answer["primary"] and answer["compared"] == len(rows)):
            raise ValueError("Expected first-pass matches and complete observations")
        groups = answer["groups"] if flags else answer
        if groups != [list(range(len(rows)))]:
            raise ValueError("Grouping changed across the process boundary")
    print("Automatic grouping passed for both worker and API requests.")


def verify(folder):
    path = str(Path(folder) / "views.avi")
    output = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 5, (480, 360))
    count = 0
    try:
        for frame in (*views(), *accessory_views()):
            output.write(frame)
            count += 1
    finally:
        output.release()

    # Reproduce the actual worker and the second-pass box reacquisition.
    measurements = faces(path, 0, count * 200)
    rows = []
    if len(measurements) != count:
        raise ValueError("Unexpected frame count")
    for at, _, _, _, _, _, boxes in measurements:
        if len(boxes) != 1 or boxes[0][1] < 0.8:
            raise ValueError(f"Missing or ambiguous detection at {at}")
        rows.append({"start_ms": at, "end_ms": at + 100, "box": {"xyxy": boxes[0][0]}})
    pairs, _ = describe(path, rows, density=True)

    def group(order):
        return group_observations(
            rows,
            list(range(len(rows))),
            [pairs[i] for i in order],
            use_edge=edge_model() is not None,
        )["groups"]

    groups = group(range(len(rows)))
    print("Synthetic view groups", groups)
    if groups != [list(range(len(rows)))]:
        raise ValueError("Synthetic views did not group")
    rng = np.random.default_rng(399)
    for _ in range(100):
        order = rng.permutation(len(rows))
        shuffled = group(order)
        if shuffled != groups:
            raise ValueError("View order changed the group")
    print("All 19 views stayed together across 100 shuffles.")
    verify_process(path, rows)
    rows[1]["spans"] = [(0, 100), (200, 300)]
    groups = group(range(len(rows)))
    if any(0 in group and 1 in group for group in groups):
        raise ValueError("Simultaneous appearances grouped")
    print("Simultaneous observations stayed separate")


def verify_small_faces(folder):
    """Measure native landmark recovery separately from the grouping decision."""
    path = str(Path(folder) / "small-face.avi")
    frames = [*views(), *accessory_views()]
    output = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 5, (1920, 1080))
    try:
        for width in (480, 360, 288, 240, 192, 160):
            for position in (0, 2, 7, 8, 10):
                image = np.full((1080, 1920, 3), 127, dtype=np.uint8)
                height = width * 3 // 4
                image[300 : 300 + height, 500 : 500 + width] = cv2.resize(
                    frames[position], (width, height), interpolation=cv2.INTER_AREA
                )
                output.write(image)
    finally:
        output.release()
    rows = [
        {"start_ms": at, "end_ms": at + 100, "box": {"xyxy": boxes[0][0]}}
        for at, _, _, _, _, _, boxes in faces(path, 0, 6000)
        if len(boxes) == 1
    ]
    report = automatic_faces(path, rows)
    groups = report["groups"]
    usable = report["compared"]
    print("1080p test", len(rows), "detected,", usable, "usable, groups", list(map(len, groups)))
    if usable != 30 or groups != [list(range(30))]:
        raise ValueError("Small faces were missed or split")
    # A mismatched stored box must not silently bind to a different face.
    rows[-1]["box"] = {"xyxy": [0.05, 0.1, 0.25, 0.4]}
    wrong = automatic_faces(path, rows[-1:])
    if wrong["compared"] != 0:
        raise ValueError("Matched a different detection")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        verify(folder)
        verify_small_faces(folder)
