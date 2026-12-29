"""Replay one-frame signs with and without visual index ticks using the local OCR worker."""

import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from PIL import Image, ImageDraw, ImageFont

from indexer.policy.tracks import OCR_PYTHON
from indexer.providers.ocr import screen_spans
from indexer.worker.stages.vision import samples

FPS = 30
DURATION = 3000
SIGNS = {2: "BLUE LANTERN", 38: "GREEN STATION", 84: "BLUE LANTERN"}


def fixture(path):
    font = ImageFont.load_default(size=68)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        size = (960, 540)
        stream.cctx.width, stream.cctx.height = size
        stream.cctx.pix_fmt = "yuv420p"
        for frame in range(FPS * DURATION // 1000):
            image = Image.new("RGB", size)
            if frame in SIGNS:
                ImageDraw.Draw(image).text(
                    (480, 270), SIGNS[frame], fill="white", font=font, anchor="mm"
                )
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())


def score(spans):
    def normalize(label):
        return "".join(label.casefold().split())

    truth = Counter(
        (i * 1000 // FPS, (i + 1) * 1000 // FPS, normalize(label)) for i, label in SIGNS.items()
    )
    observed = Counter((row["start_ms"], row["end_ms"], normalize(row["label"])) for row in spans)
    return {
        "matches": (truth & observed).total(),
        "misses": (truth - observed).total(),
        "extra": (observed - truth).total(),
    }


def run(path, ticks):
    result = subprocess.check_output(
        [
            str(OCR_PYTHON.resolve()),
            "-m",
            "tools.local_ocr",
            "ocr",
            str(path),
            "0",
            str(DURATION),
            "--indexed-ticks",
        ],
        input=json.dumps(ticks).encode(),
        timeout=90,
    )
    rows = json.loads(result)
    return {"samples": len(rows), **score(screen_spans(rows, 0, DURATION))}


def main():
    if not OCR_PYTHON.is_file():
        raise SystemExit("Install the local OCR provider to run this comparison.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "signs.mp4"
        fixture(path)
        ticks = [ms for ms, *_ in samples(path, DURATION)]
        baseline = run(path, [])
        indexed = run(path, ticks)
        print(json.dumps({"periodic": baseline, "with_index": indexed}, indent=2))
        if indexed["misses"] or indexed["extra"]:
            raise SystemExit("Expected all three signs at their exact source times.")


if __name__ == "__main__":
    main()
