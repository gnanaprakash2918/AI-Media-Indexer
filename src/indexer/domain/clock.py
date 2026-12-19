import re
from fractions import Fraction
from math import floor
from typing import Protocol


class TimeBase(Protocol):
    @property
    def tb_num(self) -> int: ...
    @property
    def tb_den(self) -> int: ...
    @property
    def origin_pts(self) -> int: ...


def to_elapsed(pts: int, clock: TimeBase) -> Fraction:
    return Fraction((pts - clock.origin_pts) * clock.tb_num, clock.tb_den)


def first_tick_at_or_after(ms: int, clock: TimeBase) -> int:
    return clock.origin_pts - ((-ms * clock.tb_den) // (1000 * clock.tb_num))


def parse_elapsed(value: str) -> Fraction:
    match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", value)
    if not match:
        raise ValueError("Invalid elapsed time")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + Fraction(seconds)


def format_elapsed(seconds: Fraction) -> str:
    if seconds < 0:
        raise ValueError("Negative elapsed time")
    total = floor(seconds * 1000 + Fraction(1, 2))
    h, rest = divmod(total, 3600000)
    m, rest = divmod(rest, 60000)
    s, ms = divmod(rest, 1000)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def intersect(a, b):
    if overlaps(a, b):
        return max(a[0], b[0]), min(a[1], b[1])
    return None


def duration_union(spans):
    edge = None
    total = 0
    for start, end in sorted(spans):
        if start >= end:
            raise ValueError("Empty span")
        total += max(0, end - max(start, edge if edge is not None else start))
        edge = max(edge, end) if edge is not None else end
    return total


def window_owner(start: int, end: int, core: int) -> int:
    if end < start or core <= 0:
        raise ValueError("Invalid core")
    return (start + end) // (2 * core)
