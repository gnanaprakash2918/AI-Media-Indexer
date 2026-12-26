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


def fast_box(x, index, zoom):
    radius = (10, 11, 12, 11, 10, 9, 8, 9)[index % 8] if zoom else 10
    return x - radius, 51 - radius, x + radius - 1, 50 + radius


def fixture(dest, disappear, occlusion=False, fast=False, replacement=False, zoom=False):
    # A moving red disk passes a stationary distractor twice. Ground truth is known per PTS.
    data = []
    for index in range(10 if fast else 52):
        x = 34 + 48 * index if fast else 45 + 6 * min(index, 51 - index)
        image = Image.new("RGB", (480 if fast else 320, 180), "#324050")
        draw = ImageDraw.Draw(image)
        draw.ellipse((205, 102, 263, 160), fill="#e29445")
        if fast:
            draw.ellipse(fast_box(x, index, zoom), fill="#e25c1a", outline="white", width=2)
            draw.line((x - 5, 47, x + 5, 54), "black", width=3)
        else:
            # Replace the target in place, then bring it back after the gap.
            color = "#26ade5" if replacement and 2 <= index < 7 else "#fc452b"
            draw.ellipse((x - 26, 25, x + 26, 77), fill=color)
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


def check(
    infer, reverse, disappear=False, occlusion=False, fast=False, replacement=False, zoom=False
):
    fast = fast or zoom
    with TemporaryDirectory() as root:
        directory = Path(root)
        truth = fixture(directory, disappear, occlusion, fast, replacement, zoom)
        request = {
            "at_ms": round((len(truth) - 1) * 1000 / 24) if reverse else 0,
            "box": [16 / 320, 22 / 180, 74 / 320, 81 / 180],
            "points": [[45 / 320, 51 / 180, 1]],
            "duration_ms": 2200,
            "reverse": reverse,
        }
        if fast:
            i = len(truth) - 1 if reverse else 0
            lft, top, right, bottom = fast_box(truth[i], i, zoom)
            request.update(
                box=[(lft - 1) / 480, (top - 1) / 180, (right + 2) / 480, (bottom + 2) / 180],
                points=[],
            )
        begin = perf_counter()
        result = infer(str(directory / "move.mp4"), request)
        elapsed = perf_counter() - begin
        errors = []
        overlaps = []
        for frame in result["frames"]:
            i = round(frame["at"] * 24 / 1000)
            mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["png"]))))[:, :, 3] > 0
            _, x = np.where(mask)
            if fast:
                silhouette = Image.new("1", (mask.shape[1], mask.shape[0]))
                ImageDraw.Draw(silhouette).ellipse(fast_box(truth[i], i, zoom), fill=1)
                expected = np.asarray(silhouette)
            else:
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
                    "fast": fast,
                    "zoom": zoom,
                    "replacement": replacement,
                    "minimum_iou_at": int(np.argmin(overlaps)) if overlaps else None,
                    "frames": len(errors),
                    "seconds": round(elapsed, 2),
                    "max_error_px": max(errors, default=None),
                    "minimum_iou": min(overlaps, default=None),
                    "reason": result["reason"],
                }
            )
        )
        count = 25 if disappear else 2 if replacement else len(truth)
        if (disappear or replacement) and result["reason"] != "lost":
            raise RuntimeError("Tracker should end at the last observed frame")
        if [f["at"] for f in result["frames"]] != [round(i * 1000 / 24) for i in range(count)]:
            raise RuntimeError("Unexpected frame coverage")
        if max(errors) > 5 or min(overlaps) < 0.8:
            raise RuntimeError("Moving subject not followed throughout")


if __name__ == "__main__":
    from tools.local_mask import infer

    args = argparse.ArgumentParser()
    args.add_argument("--reverse", action="store_true")
    scenario = args.add_mutually_exclusive_group()
    for option in ("disappear", "occlusion", "fast", "replacement", "zoom"):
        scenario.add_argument("--" + option, action="store_true")
    config = args.parse_args()
    if config.reverse and (config.disappear or config.replacement):
        args.error("Loss checks start from the first frame")
    check(infer, **vars(config))
