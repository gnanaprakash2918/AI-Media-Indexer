"""Measure warm batched retrieval over synthetic inputs, never personal data."""

import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

from .gpu import setup
from .weights import check


def fixture():
    from PIL import Image

    root = Path(".local/fixtures")
    source = root / "lantern.mp4"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != json.loads((root / "manifest.json").read_bytes())[".mp4"]
    ):
        raise ValueError("Only the generated fixture is permitted")
    frames = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-vf",
            r"select=eq(n\,0)+eq(n\,100)",
            "-frames:v",
            "2",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        timeout=30,
    )
    size = 320 * 180 * 3
    if len(frames) != 2 * size:
        raise ValueError("Unexpected samples")
    return [Image.frombytes("RGB", (320, 180), frames[i : i + size]) for i in (0, size)]


def main():
    handles = setup()
    import numpy as np

    from src.indexer.providers.onnx import BGE, Siglip

    inputs = ["The train departs at noon.", "A cake with icing.", "When does the train leave?"]
    bge = BGE(check("text_index"))
    start = perf_counter()
    rows = bge.encode(inputs)
    scores = [float(row[0] @ rows[2][0]) for row in rows[:2]]
    if np.argmax(scores) != 0 or not all(s for _, s in rows):
        raise RuntimeError("Text retrieval failed")
    print(
        json.dumps(
            {
                "model": "bge-m3",
                "device": "cuda",
                "nearest": 0,
                "cosines": scores,
                "first_batch_ms": round(1000 * (perf_counter() - start)),
            }
        ),
        flush=True,
    )
    del bge
    images = fixture()
    vision = Siglip(check("image"))
    start = perf_counter()
    matrix = vision.frames(images)
    query = vision.questions(["a solid blue screen"])[0]
    scores = (matrix @ query).tolist()
    if np.argmax(scores) != 1:
        raise RuntimeError("Frame retrieval failed")
    print(
        json.dumps(
            {
                "model": "siglip2",
                "device": "cuda",
                "nearest_ms": 4000,
                "cosines": scores,
                "first_batch_ms": round(1000 * (perf_counter() - start)),
            }
        )
    )
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    main()
