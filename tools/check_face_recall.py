"""Multi-person detection and grouping under varied light, framing and scale."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from tools.check_face_groups import accessory_views, views
from tools.local_tracks import faces
from tools.track_compare import automatic_faces


def measure(path):
    variants = list(views()) + list(accessory_views())
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 5, (1920, 1080))
    foreground = variants[0]
    sizes = [360, 240, 180, 144, 120]
    cases = []
    try:
        for width in sizes:
            for idx in [0, 1, 3, 6, 7, 9, 12, 14, 16, 18]:
                image = np.full((1080, 1920, 3), 90, np.uint8)
                image[300:660, 120:600] = foreground
                h = width * 3 // 4
                image[300 : 300 + h, 1170 : 1170 + width] = cv2.resize(
                    variants[idx], (width, h), interpolation=cv2.INTER_AREA
                )
                writer.write(image)
                cases.append((width, idx))
    finally:
        writer.release()
    rows = []
    misses = []
    extras = 0
    for at, *_, boxes in faces(path, 0, 200 * len(cases)):
        back = [box for box, score in boxes if box[0] > 0.55]
        extras += abs(len(boxes) - len(back) - 1) + max(0, len(back) - 1)
        if len(back) == 1:
            rows.append({"start_ms": at, "end_ms": at + 100, "box": {"xyxy": back[0]}})
        else:
            misses.append(cases[at // 200])
    print(
        "Detected",
        len(rows),
        "of",
        len(cases),
        "secondary faces. Missing",
        misses,
        "foreground errors or duplicates",
        extras,
        flush=True,
    )
    report = automatic_faces(path, rows)
    print("Usable", report["compared"], "groups", list(map(len, report["groups"])), flush=True)
    return len(rows), extras, report


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        detected, extras, report = measure(str(Path(work) / "crowd.avi"))
        if detected < 38 or extras or report["groups"] != [list(range(detected))]:
            raise ValueError("Missed, duplicate or fragmented background observations")
