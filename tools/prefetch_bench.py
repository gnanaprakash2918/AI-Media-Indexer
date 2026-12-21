"""Decode a generated minute with a fixed stand-in for GPU latency. No user files."""

import asyncio
import hashlib
import json
import statistics
import subprocess
import tempfile
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np

from indexer.worker.stages import vision


async def run(path, worker=vision):
    calls = 0

    async def model(request, _):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.04)
        # Inputs with the same bytes produce identical 768-float payloads.
        return np.stack(
            [
                np.tile(np.frombuffer(hashlib.sha256(p.encode()).digest(), dtype="u1"), 24).astype(
                    "<f4"
                )
                for p in request["samples"]
            ]
        )

    async def check():
        pass

    cuts = set()
    tracemalloc.start()
    with patch.object(worker, "rank", model), patch.object(worker, "stop"):
        start = time.perf_counter()
        batches = await worker.encode(path, 60000, check, cuts)
        elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    digest = hashlib.sha256(json.dumps(sorted(cuts)).encode())
    for times, raw in batches:
        digest.update(json.dumps(times).encode())
        digest.update(raw)
    return {
        "seconds": round(elapsed, 3),
        "peak_python_bytes": peak,
        "batches": calls,
        "frames": sum(len(t) for t, _ in batches),
        "embedding_bytes": sum(len(raw) for _, raw in batches),
        "fingerprint": digest.hexdigest(),
    }


async def measure(workers):
    results = {key: [] for key in workers}
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "sample.mp4"
        await asyncio.to_thread(
            subprocess.run,
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x180:r=12:d=60",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                str(path),
            ],
            check=True,
        )
        for i in range(4):
            for key in workers if i % 2 == 0 else reversed(workers):
                results[key].append(await run(path, workers[key]))
    if len({x["fingerprint"] for group in results.values() for x in group}) != 1:
        raise ValueError("Frame timestamps, cuts or model inputs changed")
    return {
        key: {
            **values[-1],
            "seconds": statistics.median(x["seconds"] for x in values),
            "peak_python_bytes": max(x["peak_python_bytes"] for x in values),
        }
        for key, values in results.items()
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(measure({"current": vision})), indent=2))
