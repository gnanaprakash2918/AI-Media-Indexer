from fractions import Fraction

import av

from indexer.domain.clock import first_tick_at_or_after, to_elapsed
from indexer.domain.types import StreamClock
from indexer.media.video import configure_scan


def frames(path, start: int, end: int, *, allowed: tuple[int, int], scan: bool = False):
    # A file decoder may read container indexes and preroll. Require a complete
    # approved rendition before even opening its compressed packets.
    if not 0 == allowed[0] <= start < end <= allowed[1]:
        raise PermissionError
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        tb = stream.time_base
        if (
            not tb
            or stream.duration is None
            or (max(0, stream.start_time or 0) + stream.duration) * tb * 1000 > allowed[1]
        ):
            raise PermissionError
        if scan:
            configure_scan(stream)
        # Preview timestamps share the player's zero. A video track may
        # begin later than the audio, including on a seek into its preroll.
        clock = StreamClock(origin_pts=0, tb_num=tb.numerator, tb_den=tb.denominator)
        tick = first_tick_at_or_after(start, clock)
        container.seek(tick, stream=stream, backward=True, any_frame=False)
        last = None
        for frame in container.decode(stream):
            if frame.pts is None or last is not None and frame.pts < last:
                raise ValueError("Discontinuous source")
            last = frame.pts
            elapsed = to_elapsed(frame.pts, clock) * 1000
            if elapsed >= end:
                return
            if elapsed >= start:
                yield elapsed, frame


def pcm_shards(path, *, permitted_ms: int):
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.audio[0]
        if (
            not stream.time_base
            or stream.duration is None
            or (max(0, stream.start_time or 0) + stream.duration) * stream.time_base * 1000
            > permitted_ms
        ):
            raise PermissionError
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in container.decode(stream):
            for block in resampler.resample(frame):
                if block.pts is None:
                    raise ValueError("Missing PCM time")
                yield Fraction(block.pts, 16000), block.to_ndarray().tobytes()
        for block in resampler.resample(None):
            if block.pts is not None:
                yield Fraction(block.pts, 16000), block.to_ndarray().tobytes()
