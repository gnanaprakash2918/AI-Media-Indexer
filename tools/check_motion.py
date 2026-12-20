"""Run an isolated moving-subject check with the installed SAM provider."""

import argparse
import base64
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw


def fixture(dest, disappear, occlusion=False):
    # A moving red disk passes a stationary distractor twice. Ground truth is known per PTS.
    data = []
    for index in range(52):
        x = 45 + 6 * min(index, 51 - index)
        image = Image.new("RGB", (320, 180), "#324050")
        draw = ImageDraw.Draw(image)
        draw.ellipse((205, 102, 263, 160), fill="#e29445")
        draw.ellipse((x - 26, 25, x + 26, 77), fill="#fc452b")
        draw.ellipse((x - 15, 36, x - 6, 43), fill="#ffdfba")
        if occlusion:
            # A fixed foreground post hides the center while both edges remain visible.
            draw.rectangle((113, 0, 128, 179), fill="#adc8cd")
        if disappear and index >= 25:
            image = Image.new("RGB", (320, 180), "#324050")
            ImageDraw.Draw(image).ellipse((205, 102, 263, 160), fill="#e29445")
        image.save(dest / f"{index:03d}.png")
        data.append(x)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-framerate",
            "24",
            "-i",
            str(dest / "%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dest / "move.mp4"),
        ],
        check=True,
    )
    return data


def check(infer, reverse, disappear=False, occlusion=False):
    with TemporaryDirectory() as root:
        directory = Path(root)
        truth = fixture(directory, disappear, occlusion)
        request = {
            "at_ms": 2125 if reverse else 0,
            "box": [16 / 320, 22 / 180, 74 / 320, 81 / 180],
            "points": [[45 / 320, 51 / 180, 1]],
            "duration_ms": 2200,
            "reverse": reverse,
        }
        begin = perf_counter()
        result = infer(str(directory / "move.mp4"), request)
        elapsed = perf_counter() - begin
        errors = []
        overlaps = []
        for frame in result["frames"]:
            i = round(frame["at"] * 24 / 1000)
            mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["png"]))))[:, :, 3] > 0
            _, x = np.where(mask)
            yy, xx = np.indices(mask.shape)
            expected = (xx - truth[i]) ** 2 + (yy - 51) ** 2 <= 26**2
            if occlusion:
                expected[:, 113:129] = False
            errors.append(abs(float(x.mean()) - float(np.where(expected)[1].mean())))
            overlaps.append(float((mask & expected).sum() / (mask | expected).sum()))
        print(
            json.dumps(
                {
                    "reverse": reverse,
                    "occlusion": occlusion,
                    "minimum_iou_at": int(np.argmin(overlaps)) if overlaps else None,
                    "frames": len(errors),
                    "seconds": round(elapsed, 2),
                    "max_error_px": max(errors, default=None),
                    "minimum_iou": min(overlaps, default=None),
                    "reason": result["reason"],
                }
            )
        )
        if disappear:
            if len(errors) != 25 or result["reason"] != "lost":
                raise RuntimeError("Tracker should end at the last observed frame")
        elif len(errors) != len(truth) or max(errors) > 5 or min(overlaps) < 0.8:
            raise RuntimeError("Moving subject not followed throughout")


if __name__ == "__main__":
    from tools.local_mask import infer

    args = argparse.ArgumentParser()
    args.add_argument("--reverse", action="store_true")
    args.add_argument("--disappear", action="store_true")
    args.add_argument("--occlusion", action="store_true")
    config = args.parse_args()
    if config.disappear and (config.reverse or config.occlusion):
        args.error("Use --disappear alone")
    check(infer, config.reverse, config.disappear, config.occlusion)
