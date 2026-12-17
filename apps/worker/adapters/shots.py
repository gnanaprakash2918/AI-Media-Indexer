from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True, slots=True)
class EventSpan:
    """Canonical event interval [start_ms, end_ms) with representative frame timestamp."""

    start_ms: int
    end_ms: int
    best_frame_ms: int
    source: str = "signal"


def detect_shot_cuts(
    frames: Sequence[Image.Image],
    frame_pts_ms: Sequence[int],
    *,
    diff_threshold: float = 0.32,
    min_shot_gap_ms: int = 1200,
) -> list[int]:
    """Fast vectorized histogram+luma shot-cut detector returning cut timestamps (ms)."""
    if len(frames) < 2 or len(frames) != len(frame_pts_ms):
        return []

    sigs = []
    for im in frames:
        small = np.asarray(im.convert("RGB").resize((32, 18)), dtype=np.float32) / 255.0
        sigs.append(small.reshape(-1))
    mat = np.vstack(sigs)
    # Normalized L1 frame-to-frame delta
    deltas = np.mean(np.abs(mat[1:] - mat[:-1]), axis=1)

    cuts: list[int] = []
    last_cut = -min_shot_gap_ms
    for idx, delta in enumerate(deltas):
        ts = int(frame_pts_ms[idx + 1])
        if float(delta) >= diff_threshold and (ts - last_cut) >= min_shot_gap_ms:
            cuts.append(ts)
            last_cut = ts
    return cuts


def select_best_frame_ms(
    start_ms: int,
    end_ms: int,
    frames: Sequence[Image.Image],
    frame_pts_ms: Sequence[int],
) -> int:
    """Pick the sharpest frame inside [start_ms, end_ms), or midpoint if none."""
    candidates = [
        (i, ts)
        for i, ts in enumerate(frame_pts_ms)
        if start_ms <= ts < end_ms
    ]
    if not candidates:
        return (start_ms + end_ms) // 2

    best_ts = candidates[len(candidates) // 2][1]
    best_score = -1.0
    for idx, ts in candidates:
        gray = np.asarray(frames[idx].convert("L").resize((96, 54)), dtype=np.float32)
        gx = np.diff(gray, axis=1)
        gy = np.diff(gray, axis=0)
        sharpness = float(np.mean(gx * gx) + np.mean(gy * gy))
        if sharpness > best_score:
            best_score = sharpness
            best_ts = ts
    return best_ts


def segment_events(
    *,
    chunk_start_ms: int,
    chunk_end_ms: int,
    shot_cuts_ms: Sequence[int],
    speech_spans_ms: Sequence[tuple[int, int]],
    frames: Sequence[Image.Image],
    frame_pts_ms: Sequence[int],
    min_event_ms: int = 2000,
    max_event_ms: int = 60000,
    sentinel_ms: int = 15000,
) -> list[EventSpan]:
    """Combine shot cuts, speech turns, and sentinel windows into 2-60s canonical events."""
    if chunk_end_ms <= chunk_start_ms:
        return []

    boundaries: set[int] = {chunk_start_ms, chunk_end_ms}
    for cut in shot_cuts_ms:
        if chunk_start_ms < cut < chunk_end_ms:
            boundaries.add(int(cut))

    for sp_start, sp_end in speech_spans_ms:
        if sp_end <= chunk_start_ms or sp_start >= chunk_end_ms:
            continue
        s = max(chunk_start_ms, sp_start)
        e = min(chunk_end_ms, sp_end)
        # Snap boundary within 800ms to nearest shot cut to avoid tiny slivers
        for cut in shot_cuts_ms:
            if abs(cut - s) <= 800:
                s = cut
                break
        for cut in shot_cuts_ms:
            if abs(cut - e) <= 800:
                e = cut
                break
        boundaries.add(s)
        boundaries.add(e)

    sorted_pts = sorted(boundaries)

    # Merge slivers smaller than min_event_ms
    merged_pts = [sorted_pts[0]]
    for pt in sorted_pts[1:-1]:
        if pt - merged_pts[-1] >= min_event_ms:
            merged_pts.append(pt)
    if sorted_pts[-1] - merged_pts[-1] < min_event_ms and len(merged_pts) > 1:
        merged_pts[-1] = sorted_pts[-1]
    elif sorted_pts[-1] != merged_pts[-1]:
        merged_pts.append(sorted_pts[-1])

    # Split overly long silent/static spans using sentinel_ms (never exceeding max_event_ms)
    spans: list[EventSpan] = []
    for s, e in zip(merged_pts[:-1], merged_pts[1:], strict=True):
        cur = s
        while e - cur > max_event_ms:
            nxt = min(e, cur + sentinel_ms)
            spans.append(
                EventSpan(
                    start_ms=cur,
                    end_ms=nxt,
                    best_frame_ms=select_best_frame_ms(cur, nxt, frames, frame_pts_ms),
                    source="sentinel",
                )
            )
            cur = nxt
        if e > cur:
            spans.append(
                EventSpan(
                    start_ms=cur,
                    end_ms=e,
                    best_frame_ms=select_best_frame_ms(cur, e, frames, frame_pts_ms),
                    source="signal",
                )
            )
    return spans
