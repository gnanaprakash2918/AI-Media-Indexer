"""Compare the installed YOLOX runtimes on a moving synthetic clock."""

import json
import subprocess
import sys
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from tools.local_objects import Detector
from tools.track_models import ready


def measure(image, accelerated):
    tracemalloc.start()
    start = perf_counter()
    detector = Detector(16200 if accelerated else 0)
    if accelerated and detector.runtime is None:
        raise RuntimeError("CUDA unavailable or insufficient free GPU memory")
    rows = []
    for i in range(81):
        transform = cv2.getRotationMatrix2D((320, 240), i * 1.5, 0.48 + 0.38 * (i % 16) / 16)
        transform[0, 2] += 55 * np.sin(i / 8)
        frame = cv2.warpAffine(image, transform, (640, 480), borderValue=(160, 160, 160))
        rows.append(detector.detect(frame))
        if not i:
            first = perf_counter()
    elapsed = perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    if accelerated and detector.runtime.session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution switched to CPU")
    return rows, {
        "total_s": round(elapsed, 3),
        "first_s": round(first - start, 3),
        "peak_python_bytes": peak,
        "result_bytes": len(json.dumps(rows).encode()),
    }


def main():
    if not ready("object"):
        raise ValueError("Check the pinned YOLOX weights")
    cv2.setNumThreads(2)
    with TemporaryDirectory() as root:
        path = Path(root) / "clock.png"
        subprocess.run([sys.executable, "-m", "tools.fixture_clock", str(path)], check=True)
        image = cv2.imread(str(path))
    cpu, before = measure(image, False)
    gpu, after = measure(image, True)
    errors = []
    for original, candidate in zip(cpu, gpu, strict=True):
        if not original:
            raise ValueError("No reference detection")
        for (box, score, label), (other, value, category) in zip(original, candidate, strict=True):
            if category != label:
                raise ValueError("Changed detection class")
            errors.append((np.max(np.abs(np.asarray(box) - other)), abs(score - value)))
    if np.max(errors) > 1e-5:
        raise ValueError("Unexpected box or score drift")
    print(
        json.dumps(
            {
                "opencv": before,
                "cuda": after,
                "detections": len(errors),
                "max_box_and_score_delta": np.max(errors, axis=0).tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
