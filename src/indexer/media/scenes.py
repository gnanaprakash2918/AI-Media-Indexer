"""Measure hard cuts in the approved rendition. Preserve the native frame tick."""

import av
import numpy as np
from av.video.reformatter import VideoReformatter

from indexer.media.video import configure_scan
from indexer.telemetry import tracked


def cut(before, after):
    delta = np.abs(before.astype(np.int16) - after.astype(np.int16))
    return bool(delta.mean() >= 42 and (delta.max(axis=2) > 48).mean() >= 0.45)


@tracked
def scan(path, duration, check, report=None):
    rows: list[dict] = []
    with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
        stream = source.streams.video[0]
        configure_scan(stream)
        scaler = VideoReformatter()
        tb = stream.time_base
        previous = None
        last = None
        for i, frame in enumerate(source.decode(stream)):
            if i % 64 == 0:
                check()
            if frame.pts is None or last is not None and frame.pts <= last:
                raise ValueError("Non-monotonic PTS")
            ms = round(frame.pts * tb * 1000)
            if report and i % 64 == 0:
                report("scenes", len(rows), ms, duration)
            if ms >= duration:
                break
            if ms < 0:
                continue
            image = scaler.reformat(frame, width=64, height=36, format="rgb24").to_ndarray()
            gap = last is not None and (frame.pts - last) * tb > 0.5
            if (
                previous is None
                or gap
                or cut(previous, image)
                or ms - rows[-1]["start_ms"] >= 30000
            ):
                if rows and not gap:
                    rows[-1].update(end_ms=ms, end_pts=frame.pts)
                rows.append(
                    {
                        "key": str(frame.pts),
                        "start_pts": frame.pts,
                        "start_ms": ms,
                        "uncertain": False,
                        "overlap": False,
                        "time_base": str(tb),
                    }
                )
                if len(rows) > 50000:
                    raise ValueError("Too many scenes")
            end = frame.pts + max(1, frame.duration or 1)
            rows[-1].update(end_ms=min(duration, max(ms + 1, round(end * tb * 1000))), end_pts=end)
            previous = image
            last = frame.pts
    if not rows:
        raise ValueError("No measured video frames")
    return rows
