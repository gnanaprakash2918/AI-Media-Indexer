"""Offline loss experiment. No output from this tool authorizes publication."""

import asyncio
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from indexer.media.live import Replay, paced_file

STEP_MS = 250


def generate(path):
    # One video packet per 250 ms and no audio or decoder reordering.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x54:rate=4:duration=6",
            "-c:v",
            "ffv1",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )


def intervals(losses):
    rows: list[dict] = []
    for (continuity, _), (start, reason) in sorted(
        losses.items(), key=lambda x: (x[0][0], x[1][0])
    ):
        if (
            rows
            and rows[-1]["end_ms"] == start
            and rows[-1]["continuity"] == continuity
            and rows[-1]["reason"] == reason
        ):
            rows[-1]["end_ms"] += STEP_MS
        else:
            rows.append(
                {
                    "continuity": continuity,
                    "start_ms": start,
                    "end_ms": start + STEP_MS,
                    "reason": reason,
                }
            )
    return rows


async def run(path, speed):
    # The generated file is also the reference for the simulated reconnect.
    with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
        reference = [bytes(p) for p in source.demux() if p.pts is not None]
    if len(reference) != 24:
        raise ValueError("Expected the generated six-second fixture")
    budget = sum(map(len, reference[6:])) - len(reference[8])
    losses: dict = {}

    def lost(key, ms, reason):
        losses[key] = (ms, reason)

    ring = Replay(max_bytes=budget, on_gap=lost)
    held = {}
    peak = lag = count = 0
    started = time.monotonic()
    async for seq, ms, packet in paced_file(path, speed):
        if ms != seq * STEP_MS or packet != reference[seq]:
            raise ValueError("Unexpected packet clock or payload")
        count += 1
        lag = max(lag, round((time.monotonic() - started) * 1000 - ms / speed))
        if seq in (3, 8):
            held[seq] = (ms, packet)
            continue
        ring.accept(0, seq, ms, packet)
        peak = max(peak, ring.bytes)
        # One reorder is within tolerance. The other arrives 2.5 s late.
        if seq in (4, 18):
            delayed = 3 if seq == 4 else 8
            ring.accept(0, delayed, *held.pop(delayed))
            peak = max(peak, ring.bytes)
    if count != len(reference) or held:
        raise ValueError("Incomplete replay")
    watermark = ring.watermark(3000)

    def prefix():
        return min(watermark, min((ms for ms, _ in losses.values()), default=watermark))

    report = {
        "speed": speed,
        "packets": count,
        "budget_bytes": budget,
        "peak_buffer_bytes": peak,
        "max_capture_lag_ms": lag,
        "losses": intervals(losses),
        "reviewed_watermark_ms": watermark,
        "intact_prefix_ms": prefix(),
    }

    # Simulate recovering missing packets into a separate archive. A later
    # timestamp alone cannot close a hole. Identity, clock and bytes must agree.
    for seq, ms, packet in recovered(path):
        key = (0, seq)
        if key in losses and losses[key] == (ms, "capacity") and packet == reference[seq]:
            del losses[key]
    report["after_capacity_replay_ms"] = prefix()
    for seq, ms, packet in recovered(path):
        key = (0, seq)
        if key in losses and losses[key][0] == ms and packet == reference[seq]:
            del losses[key]
    report["after_full_replay_ms"] = prefix()
    return report


def recovered(path):
    with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
        for seq, packet in enumerate(source.demux()):
            if packet.pts is not None:
                yield seq, round(packet.pts * packet.time_base * 1000), bytes(packet)


async def main():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "replay.mkv"
        generate(path)
        print(json.dumps([await run(path, s) for s in (1, 2, 4)], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
