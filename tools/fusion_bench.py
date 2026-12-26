"""Cold/warm, cross-channel benchmark using only generated video and words."""

import asyncio
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from indexer.api.routes.similar import question_vector
from indexer.providers.local import stop, unpack
from indexer.worker.stages import text as captions
from indexer.worker.stages import vision


async def run():
    async def check():
        return

    with TemporaryDirectory() as td:
        path = Path(td) / "probe.mp4"
        await asyncio.to_thread(
            subprocess.run,
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:s=640x360:r=25:d=32,drawbox=color=blue:t=fill:enable='between(t,16,20)'",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                path,
            ],
            check=True,
        )
        before = perf_counter()
        batches = await vision.encode(path, 32000, check)
        stop()  # The first search should still measure a cold process.
        elapsed = perf_counter() - before
        times = [ms for ts, _ in batches for ms in ts]
        vectors = np.vstack([unpack(raw, len(ts)) for ts, raw in batches])
        samples = ["a blue square", "a red screen"]
        readings = []
        for i in range(3):
            before = perf_counter()
            q = await question_vector("a blue screen")
            texts = await captions.encode(samples, check)
            readings.append(round(perf_counter() - before, 3))
            assert len(texts) == 2 and 16000 <= times[np.argmax(vectors @ q)] <= 20000
        print(
            json.dumps(
                {
                    "video_s": 32,
                    "samples": len(times),
                    "vision_index_s": round(elapsed, 3),
                    "query_pair_s": readings,
                    "best_blue_ms": times[np.argmax(vectors @ q)],
                }
            )
        )


async def main():
    try:
        await run()
    finally:
        stop()
        await asyncio.sleep(0.5)


if __name__ == "__main__":
    asyncio.run(main())
