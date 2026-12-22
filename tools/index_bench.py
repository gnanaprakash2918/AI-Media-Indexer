"""Measure the actual worker on one generated minute without accessing a library."""

import argparse
import asyncio
import hashlib
import json
import subprocess
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from indexer.media.scenes import scan
from indexer.providers.local import enabled
from indexer.worker.stages import vision
from indexer.worker.stages.index import encode_features

DURATION = 60000


async def measure(path, gpu):
    digest = hashlib.sha256()
    start = perf_counter()
    samples = 0
    for ms, pixels, cut in vision.samples(path, DURATION):
        digest.update(str((ms, cut)).encode())
        digest.update(pixels)
        samples += 1
    sample_time = perf_counter() - start
    start = perf_counter()
    scenes = scan(path, DURATION, lambda: None)
    result = {
        "samples": samples,
        "sample_sha256": digest.hexdigest(),
        "sample_s": round(sample_time, 3),
        "scenes_s": round(perf_counter() - start, 3),
        "scenes_sha256": hashlib.sha256(json.dumps(scenes, sort_keys=True).encode()).hexdigest(),
    }
    if gpu:
        if not enabled() or not enabled("text_index"):
            raise RuntimeError("Install and enable the local image and text encoders")
        # Time the cold caption and visual stages as one job, including decoding.
        stages = {}

        async def progress(topic=None):
            if topic:
                stages[topic] = perf_counter()

        cuts = set()
        vectors = []
        texts = [f"Test pattern number {i}" for i in range(48)]
        start = perf_counter()
        embeddings = await encode_features(texts, path, DURATION, progress, cuts, vectors)
        elapsed = perf_counter() - start
        if len(embeddings) != len(texts) or sum(len(t) for t, _ in vectors) != samples:
            raise ValueError("Missing embeddings")
        evidence = hashlib.sha256(str(sorted(cuts)).encode())
        for vector in embeddings:
            evidence.update(vector)
        for times, raw in vectors:
            evidence.update(str(times).encode())
            evidence.update(raw)
        result.update(
            combined_s=round(elapsed, 3),
            text_s=round(stages["job.frames"] - start, 3),
            vector_bytes=sum(map(len, embeddings)) + sum(len(raw) for _, raw in vectors),
            vector_sha256=evidence.hexdigest(),
        )
        await asyncio.sleep(0.5)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Also run the installed CUDA models")
    args = parser.parse_args()
    with TemporaryDirectory() as root:
        path = Path(root) / "probe.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=1920x1080:r=30:d=60",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-threads",
                "4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            check=True,
        )
        tracemalloc.start()
        result = asyncio.run(measure(path, args.gpu))
        result["peak_python_bytes"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
