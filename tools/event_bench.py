"""Measure detector timing against a generated clip with positive and negative intervals."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from indexer.policy.tracks import PYTHON
from indexer.worker.stages.tracks import unpack


def timing(spans, truth):
    a, b = truth
    if a < 0 or a >= b:
        raise ValueError("Invalid reference")
    observed = correct = cursor = 0
    for start, end in sorted(spans):
        if not 0 <= start < end:
            raise ValueError("Invalid detector interval")
        start = max(start, cursor)
        observed += max(0, end - start)
        correct += max(0, min(b, end) - max(a, start))
        cursor = max(cursor, end)
    return {
        "observed_ms": observed,
        "correct_ms": correct,
        "extra_ms": observed - correct,
        "missed_ms": b - a - correct,
        "precision": round(correct / observed, 4) if observed else 0,
        "recall": round(correct / (b - a), 4),
        "iou": round(correct / (observed + b - a - correct), 4),
    }


def measure():
    with TemporaryDirectory() as work:
        clock = Path(work) / "clock.png"
        clip = Path(work) / "fixture.mp4"
        subprocess.run([PYTHON, "-m", "tools.fixture_clock", clock], timeout=60, check=True)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-loop",
                "1",
                "-framerate",
                "25",
                "-i",
                clock,
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=750:sample_rate=16000:duration=6",
                "-vf",
                "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='lt(t,2)+gte(t,8)'",
                "-af",
                "adelay=4000,apad",
                "-t",
                "14",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                clip,
            ],
            timeout=60,
            check=True,
        )
        spans = {}
        results = {}
        for kind, label, truth in [
            ("object", "clock", (2000, 8000)),
            ("sound", "Sine wave", (4000, 10000)),
        ]:
            raw = subprocess.check_output(
                [PYTHON, "-m", "tools.local_tracks", kind, clip, "0", "14000"], timeout=180
            )
            events = unpack(kind, json.loads(raw), 0, 14000)
            spans[kind] = [(r["start_ms"], r["end_ms"]) for r in events if r["label"] == label]
            results[kind] = timing(spans[kind], truth)
        common = [
            (max(a, x), min(b, y))
            for a, b in spans["object"]
            for x, y in spans["sound"]
            if max(a, x) < min(b, y)
        ]
        results["overlap"] = timing(common, (4000, 8000))
        return results


if __name__ == "__main__":
    scores = measure()
    print(json.dumps(scores, indent=2))
    if not all(r["correct_ms"] > 0 for r in scores.values()):
        raise SystemExit("Missing evidence in the expected interval")
