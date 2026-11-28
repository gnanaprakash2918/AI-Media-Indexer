"""Baseline test: Burned-in timecode parsing and ms alignment."""

from __future__ import annotations

import re


TIMECODE_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})(?:[:.](\d{2,3}))?")


def parse_timecode_ms(text: str, fps: float = 30.0) -> int | None:
    """Parse HH:MM:SS:FF or HH:MM:SS.mmm burned-in timecode into integer milliseconds."""
    match = TIMECODE_RE.search(text)
    if not match:
        return None
    hh, mm, ss = int(match.group(1)), int(match.group(2)), int(match.group(3))
    frac = match.group(4)
    ms = 0
    if frac is not None:
        if len(frac) == 3:
            ms = int(frac)
        else:
            ms = int(round((int(frac) / fps) * 1000.0))
    return ((hh * 3600) + (mm * 60) + ss) * 1000 + ms


def test_timecode_parsing_within_one_frame() -> None:
    """Timecode parser must match presentation ms within one frame (<34ms at 30fps)."""
    expected_ms = (1 * 3600 + 12 * 60 + 3) * 1000 + 500
    parsed_frames = parse_timecode_ms("01:12:03:15", fps=30.0)
    parsed_millis = parse_timecode_ms("01:12:03.500")
    assert parsed_frames is not None
    assert abs(parsed_frames - expected_ms) <= 34
    assert parsed_millis == expected_ms
