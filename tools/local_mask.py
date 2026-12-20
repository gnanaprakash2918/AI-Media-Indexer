"""Run one local SAM 2.1 session on a measured clip. Inputs stay on the machine."""

import base64
import io
import json
import os
import sys
from collections import deque

import av
import numpy as np
from PIL import Image

from indexer.media.scenes import cut
from indexer.providers.mask import ROOT, verify


def window(path, at, duration, reverse):
    """Resolve the frame visible at the playhead and decode in presentation order."""
    frames: deque = deque(maxlen=120)
    reason = "end"
    with av.open(str(path), options={"protocol_whitelist": "file"}) as movie:
        video = movie.streams.video[0]
        tb = video.time_base
        start = max(0, at - duration if reverse else at)
        movie.seek(int(start / 1000 / tb), stream=video, backward=True)
        previous = None
        for frame in movie.decode(video):
            if frame.pts is None or frame.rotation % 90:
                raise ValueError("Unsupported rotation or missing PTS")
            ms = round(frame.pts * tb * 1000)
            if ms < 0 or (reverse and ms < start):
                continue
            if reverse and ms > at or not reverse and ms >= at + duration:
                break
            if not reverse and ms <= at:
                frames.clear()
            if frames and ms <= frames[-1][0]:
                raise ValueError("Discontinuous presentation clock")
            if not reverse and frames and (len(frames) >= 120 or ms - frames[0][0] >= duration):
                reason = "limit"
                break
            if reverse and len(frames) >= 120:
                reason = "limit"
            ratio = min(1, 720 / max(frame.width, frame.height))
            w, h = max(1, round(frame.width * ratio)), max(1, round(frame.height * ratio))
            img = frame.reformat(width=w, height=h, format="rgb24").to_image()
            # Prompts and overlays use the displayed image, including phone orientation.
            if frame.rotation:
                img = img.rotate(frame.rotation, expand=True)
            if frames and frames[-1][3].size != img.size:
                raise ValueError("Video geometry changed inside a mask run")
            small = np.asarray(img.resize((64, 36)))
            if frames and (ms - frames[-1][0] > 250 or cut(previous, small)):
                reason = "gap" if ms - frames[-1][0] > 250 else "cut"
                if not reverse:
                    break
                frames.clear()
            if frames:
                frames[-1][1] = min(ms, frames[-1][1])
            end = frame.pts + max(1, frame.duration or 1)
            frames.append([ms, min(ms + 250, max(ms + 1, round(end * tb * 1000))), frame.pts, img])
            previous = small
        if not frames or len(frames) > 120:
            raise ValueError("Missing anchor frame")
        # Keep the complete anchor frame and drop a partial frame at the far end.
        while len(frames) > 1 and frames[-1][1] - frames[0][0] > duration:
            if reverse:
                frames.popleft()
            else:
                frames.pop()
            if reason == "end":
                reason = "limit"
        if reverse:
            frames.reverse()
        if abs(frames[0][0] - at) > 250:
            raise ValueError("Anchor falls in a gap")
        return list(frames), [tb.numerator, tb.denominator], reason


def encode(mask):
    image = Image.fromarray(mask).convert("1")
    image = image.convert("L").convert("RGBA")
    image.putalpha(image.getchannel("R"))
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=2)
    return base64.b64encode(out.getvalue()).decode("ascii")


def plausible(mask, last, prompt):
    """Reject empty masks, jumps to another subject and sudden scale changes."""
    area = int(mask.sum())
    if area < 4:
        return False
    if last is None:
        h, w = mask.shape
        x, y, r, b = prompt
        inside = mask[int(y * h) : int(np.ceil(b * h)), int(x * w) : int(np.ceil(r * w))]
        return int(inside.sum()) >= 0.35 * area
    before = int(last.sum())
    if not before / 4 <= area <= before * 4:
        return False
    if (mask & last).sum() >= 0.05 * min(area, before):
        return True
    y0, x0 = np.where(last)
    y1, x1 = np.where(mask)
    # Fast subjects can move entirely outside their last silhouette.
    displacement = np.hypot(x1.mean() - x0.mean(), y1.mean() - y0.mean())
    return bool(displacement <= max(12, 2 * np.sqrt(before)))


def propagate(processor, model, frames, args, device, dtype):
    """Stream one bounded clip in propagation order. Keep SAM memory across input batches."""
    session = processor.init_video_session(
        video=[frames[0][3]],
        inference_device=device,
        video_storage_device="cpu",
        processing_device="cpu",
        dtype=dtype,
    )
    processor.add_inputs_to_inference_session(
        inference_session=session, frame_idx=0, obj_ids=1, **args
    )
    yield model(session, frame_idx=0)
    for offset in range(1, len(frames), 8):
        pixels = processor.video_processor(
            videos=[f[3] for f in frames[offset : offset + 8]], device="cpu", return_tensors="pt"
        ).pixel_values_videos[0]
        for index, pixel in enumerate(pixels, offset):
            yield model(session, frame_idx=index, frame=pixel)
            # The model keeps temporal features and pointers separately from input RGB.
            session.processed_frames.pop(index - 1, None)


def infer(path, request):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    verify(ROOT)
    frames, tb, reason = window(path, request["at_ms"], request["duration_ms"], request["reverse"])
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    torch.set_num_threads(4)
    processor = Sam2VideoProcessor.from_pretrained(str(ROOT), local_files_only=True)
    model = Sam2VideoModel.from_pretrained(
        str(ROOT), local_files_only=True, use_safetensors=True
    ).eval()
    device = (
        "cuda"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 2500 * 1024**2
        else "cpu"
    )
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    model.to(device)
    width, height = frames[0][3].size
    x, y, r, b = request["box"]
    args = {"input_boxes": [[[x * width, y * height, r * width, b * height]]]}
    points = request["points"]
    if points:
        args["input_points"] = [[[[p[0] * width, p[1] * height] for p in points]]]
        args["input_labels"] = [[[int(p[2]) for p in points]]]
    results: list[dict] = []
    last = None
    with torch.inference_mode():
        for index, output in enumerate(
            propagate(processor, model, frames, args, device, torch.float32)
        ):
            if index != int(output.frame_idx):
                raise ValueError("Frame skipped")
            ms, stop, pts, _ = frames[index]
            logits = processor.post_process_masks(
                [output.pred_masks], original_sizes=[[height, width]], binarize=False
            )[0]
            scores = logits.float().cpu().numpy().reshape(height, width)
            if not np.isfinite(scores).all():
                raise ValueError("Invalid mask output")
            mask = scores > 0
            if output.object_score_logits.item() <= 0 or not plausible(mask, last, request["box"]):
                reason = "lost"
                break
            yy, xx = np.where(mask)
            box = [
                float(xx.min() / width),
                float(yy.min() / height),
                float((xx.max() + 1) / width),
                float((yy.max() + 1) / height),
            ]
            results.append(
                {"at": ms, "end": stop, "pts": str(pts), "png": encode(mask), "box": box}
            )
            last = mask
            print(f"frames {len(results)} {len(frames)}", flush=True)
        if reason != "lost" and len(results) != len(frames):
            raise ValueError("Incomplete prediction")
    return {
        "device": device,
        "tb": tb,
        "reason": reason,
        "frames": sorted(results, key=lambda f: f["at"]),
    }


if __name__ == "__main__":
    print(json.dumps(infer(sys.argv[1], json.load(sys.stdin)), allow_nan=False))
