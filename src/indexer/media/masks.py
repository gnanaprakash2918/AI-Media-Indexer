from itertools import groupby

import numpy as np


def pieces(ticks, rate):
    if rate <= 0:
        raise ValueError
    window: list[int] = []
    for pts in ticks:
        if window and pts <= window[-1]:
            raise ValueError
        if window and (len(window) == 120 or pts - window[0] >= 5 * rate):
            yield window
            window = window[-1:] if pts - window[-1] < 5 * rate else []
        window.append(pts)
    if window:
        yield window


def encode(mask):
    if mask.dtype != bool or mask.ndim != 2:
        raise ValueError
    return mask.shape, [(bool(value), sum(1 for _ in run)) for value, run in groupby(mask.flat)]


def decode(data):
    (height, width), runs = data
    if (
        min(height, width) < 1
        or height * width > 33554432
        or any(n < 1 for _, n in runs)
        or sum(n for _, n in runs) != height * width
    ):
        raise ValueError("Invalid mask")
    return np.repeat([v for v, _ in runs], [n for _, n in runs]).reshape(height, width)


def protect(reviews, frame_count, audio_approved):
    if (
        frame_count <= 0
        or len(reviews) != frame_count
        or not all(v is True for v in reviews)
        or audio_approved is not True
    ):
        raise PermissionError("Incomplete review")
