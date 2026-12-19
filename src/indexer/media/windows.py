from dataclasses import dataclass


@dataclass(frozen=True)
class Core:
    ordinal: int
    start: int
    end: int
    read_start: int
    read_end: int


def cores(duration: int, context: int = 5000, core_ms: int = 600000, first: int = 0):
    if min(duration, context, first) < 0 or core_ms < 1:
        raise ValueError("Invalid window")
    for start in range(first * core_ms, duration, core_ms):
        end = min(duration, start + core_ms)
        yield Core(
            start // core_ms, start, end, max(0, start - context), min(duration, end + context)
        )


def pcm_range(start_ms: int, end_ms: int, data_offset: int):
    if start_ms < 0 or end_ms <= start_ms or data_offset < 0:
        raise ValueError("Invalid PCM interval")
    return data_offset + 32 * start_ms, data_offset + 32 * end_ms
