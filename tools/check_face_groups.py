"""Exercise YuNet and SFace using altered views of the synthetic test avatar.

Run with .local/people/Scripts/python.exe -m tools.check_face_groups.
Roll and foreshortening in a flat fixture do not validate genuine profile accuracy.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from tools.track_compare import face_models, matches, representatives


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


def verify(folder):
    detector, _ = face_models()
    detector.setInputSize((480, 360))
    path = str(Path(folder) / "views.avi")
    output = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 5, (480, 360))
    rows = []
    try:
        for i, frame in enumerate(views()):
            output.write(frame)
            _, found = detector.detect(frame)
            if found is None or len(found) != 1 or found[0, -1] < 0.8:
                raise ValueError(f"Detection missing from view {i}")
            x, y, w, h = map(float, found[0, :4])
            box = {"xyxy": [x / 480, y / 360, (x + w) / 480, (y + h) / 360]}
            rows.append({"start_ms": 200 * i, "end_ms": 200 * i + 100, "box": box})
    finally:
        output.release()
    vectors, threshold = representatives("face", path, rows)
    groups = matches(rows, vectors, threshold, "automatic")
    print("Synthetic view groups", groups)
    if groups != [list(range(len(rows)))]:
        raise ValueError("Synthetic views did not group")
    rows[1]["spans"] = [(0, 100), (200, 300)]
    groups = matches(rows, vectors, threshold, "automatic")
    if any(0 in group and 1 in group for group in groups):
        raise ValueError("Simultaneous appearances grouped")
    print("Simultaneous observations stayed separate")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        verify(folder)
