"""Baseline test: Normalized [x1, y1, x2, y2] bounding box roundtrip."""

from __future__ import annotations

import numpy as np


def normalize_box_trbl_to_xyxy(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert [top, right, bottom, left] pixel coords to normalized [x1, y1, x2, y2]."""
    top, right, bottom, left = box
    return (
        max(0.0, min(1.0, left / width)),
        max(0.0, min(1.0, top / height)),
        max(0.0, min(1.0, right / width)),
        max(0.0, min(1.0, bottom / height)),
    )


def test_box_format_roundtrip() -> None:
    """Stored [x1, y1, x2, y2] normalized boxes draw at the exact expected pixels."""
    width, height = 640, 360
    # Original pixel box: x1=160, y1=90, x2=320, y2=270 -> TRBL = (90, 320, 270, 160)
    x1, y1, x2, y2 = normalize_box_trbl_to_xyxy((90, 320, 270, 160), width, height)
    assert (x1, y1, x2, y2) == (0.25, 0.25, 0.5, 0.75)

    canvas = np.zeros((height, width), dtype=np.uint8)
    px1, py1 = int(round(x1 * width)), int(round(y1 * height))
    px2, py2 = int(round(x2 * width)), int(round(y2 * height))
    canvas[py1:py2, px1:px2] = 255

    assert canvas[90, 160] == 255
    assert canvas[269, 319] == 255
    assert canvas[89, 160] == 0
    assert canvas[270, 320] == 0
