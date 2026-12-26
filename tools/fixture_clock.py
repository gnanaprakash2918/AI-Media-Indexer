"""Draw an analog clock for a synthetic object and sound ingestion check."""

import math
import sys

import cv2 as c
import numpy as np

img = np.full((480, 640, 3), 180, np.uint8)
a, b = 320, 240
dark = (20, 20, 20)
for r, col in [(220, dark), (205, (245, 245, 245))]:
    c.circle(img, (a, b), r, col, -1, c.LINE_AA)


def pos(i, r):
    return int(a + r * math.sin(i * math.pi / 30)), int(b - r * math.cos(i * math.pi / 30))


for i in range(60):
    c.line(
        img,
        pos(i, 196),
        pos(i, 180 if i % 5 == 0 else 189),
        dark,
        4 if i % 5 == 0 else 1,
        c.LINE_AA,
    )
    if not i % 5:
        val = str(i // 5 or 12)
        x, y = pos(i, 153)
        c.putText(
            img, val, (x - len(val) * 11, y + 13), c.FONT_HERSHEY_SIMPLEX, 1.2, dark, 3, c.LINE_AA
        )
for i, r, t in [(50, 112, 12), (10, 155, 7), (28, 171, 2)]:
    c.line(img, (a, b), pos(i, r), dark if t > 2 else (0, 0, 190), t, c.LINE_AA)
c.circle(img, (a, b), 11, dark, -1)
if not c.imwrite(sys.argv[1], img):
    raise OSError("Could not write clock")
