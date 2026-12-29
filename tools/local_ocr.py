"""Run the packaged PP-OCR models in an isolated, bounded process on a local rendition."""

import hashlib
import json
import sys
from pathlib import Path

import av
import numpy as np
from av.video.reformatter import VideoReformatter

from src.indexer.media.video import configure_scan
from src.indexer.providers.ocr import MODEL_HASHES


def recognizer():
    import rapidocr_onnxruntime as runtime

    root = Path(runtime.__file__).parent / "models"
    for name, expected in MODEL_HASHES.items():
        with (root / name).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError("OCR model verification failed")
    return runtime.RapidOCR(
        intra_op_num_threads=3,
        inter_op_num_threads=1,
        det_limit_type="max",
        det_limit_side_len=1280,
    )


def read(path, start, end, *, indexed=()):
    anchors = set(indexed)
    engine = recognizer()
    from tools.index_progress import report

    rows = []
    count = 0
    with av.open(path, options={"protocol_whitelist": "file"}) as source:
        stream = source.streams.video[0]
        configure_scan(stream)
        grid_scaler = VideoReformatter()
        image_scaler = VideoReformatter()
        tb = stream.time_base
        if start:
            source.seek(int(start / 1000 / tb), stream=stream, backward=True)
        previous = None
        last = None
        due = start
        sampled = None
        previous_result = []
        for frame in source.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing timestamp")
            ms = frame.pts * tb.numerator * 1000 // tb.denominator
            if ms < start:
                continue
            if ms >= end:
                break
            grid = (
                grid_scaler.reformat(frame, width=64, height=36, format="gray")
                .to_ndarray()
                .astype(np.int16)
            )
            cut = previous is not None and np.abs(grid - previous).mean() > 28
            previous = grid
            if ms == sampled:
                continue
            if ms >= due or (cut and ms >= due - 250):
                due = ms + 500
            elif ms not in anchors:
                continue
            sampled = ms
            if frame.rotation % 90:
                raise ValueError("Unsupported rotation")
            factor = min(1, 1440 / max(frame.width, frame.height))
            pixels = image_scaler.reformat(
                frame,
                width=max(1, int(frame.width * factor)),
                height=max(1, int(frame.height * factor)),
                format="bgr24",
            ).to_ndarray()
            pixels = np.ascontiguousarray(np.rot90(pixels, frame.rotation // 90))
            if last is None or not np.array_equal(last, pixels):
                result, _ = engine(pixels)
                previous_result = []
                height, width = pixels.shape[:2]
                for polygon, label, score in result or []:
                    if not label.strip() or score < 0.65:
                        continue
                    normalized = [[float(x / width), float(y / height)] for x, y in polygon]
                    previous_result.append([normalized, label, float(score)])
                last = pixels
            count += len(previous_result)
            report(ms, len(rows) + 1)
            if count > 20000:
                raise ValueError("OCR capacity exceeded")
            rows.append(
                [
                    frame.pts,
                    max(1, frame.duration or 1),
                    tb.numerator,
                    tb.denominator,
                    (-frame.rotation) % 360,
                    previous_result,
                ]
            )
    return rows


if __name__ == "__main__":
    _, kind, path, a, b, *options = sys.argv
    if kind != "ocr" or not 0 <= int(a) < int(b) <= int(a) + 300000:
        raise ValueError("Invalid OCR window")
    indexed = json.load(sys.stdin) if options == ["--indexed-ticks"] else ()
    print(json.dumps(read(path, int(a), int(b), indexed=indexed), allow_nan=False))
