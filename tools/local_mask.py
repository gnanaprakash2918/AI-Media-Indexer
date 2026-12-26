"""Run one local SAM 2.1 session on a measured clip. Inputs stay on the machine."""

import base64
import io
import json
import os
import sys
from collections import deque

import av
import numpy as np
from PIL import Image, ImageFilter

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


def load_model():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    verify(ROOT)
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
    return processor, model, device


def relocated(previous, current, mask):
    """Find a distinctive local translation and scale. Never publish a copied silhouette."""
    h, w = mask.shape
    yy, xx = np.nonzero(mask)
    if len(xx) < 36 or previous.size != current.size or previous.size != (w, h):
        return None
    left, right, top, bottom = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    size = max(right - left, bottom - top)
    pad = max(3, int(size * 0.15))
    xs = np.linspace(max(0, left - pad), min(w - 1, right + pad), 15).round().astype(int)
    ys = np.linspace(max(0, top - pad), min(h - 1, bottom + pad), 15).round().astype(int)
    # Include measured edges to distinguish adjacent translations on flat subjects.
    xs = np.unique(np.append(xs, [left, right - 1]))
    ys = np.unique(np.append(ys, [top, bottom - 1]))
    y, x = np.meshgrid(ys, xs, indexing="ij")
    y, x = y.flatten(), x.flatten()
    # On small objects a single compressed edge pixel can dominate the error
    # after resampling. Smooth only the comparison, never the model input.
    if size < 48:
        smoothing = ImageFilter.GaussianBlur(0.85)
        previous, current = previous.filter(smoothing), current.filter(smoothing)
    before = np.asarray(previous, dtype=np.int16)[y, x]
    after = np.asarray(current, dtype=np.int16)
    inside = mask[y, x]
    if inside.sum() < 16 or before.std(axis=0).mean() < 10:
        return None
    # The search area must include jumps greater than one object diameter.
    # Keep its cost bounded even on full-size frames. Refine several peaks so
    # grid alignment cannot hide an equally good competing match.
    radius = min(112, max(48, int(size * 3.5)))
    stride = radius // 22
    separation = max(4, int(size * 0.28))

    width, height = right - left, bottom - top

    def geometry(scale):
        nw, nh = max(1, round(width * scale)), max(1, round(height * scale))
        return left + (width - nw) // 2, top + (height - nh) // 2, nw, nh

    def candidates(u, v, scale=1.0):
        x0, y0, nw, nh = geometry(scale)
        ok = (x0 + u >= 0) & (x0 + nw + u <= w) & (y0 + v >= 0) & (y0 + nh + v <= h)
        u, v = u[ok], v[ok]
        # Only the background halo may extend past the image boundary.
        scaled_x = x0 + np.floor((x - left + 0.5) * nw / width).astype(int)
        scaled_y = y0 + np.floor((y - top + 0.5) * nh / height).astype(int)
        sy = (scaled_y + v[:, None]).clip(0, h - 1)
        sx = (scaled_x + u[:, None]).clip(0, w - 1)
        errors = np.abs(after[sy, sx] - before)
        score = 0.65 * errors[:, inside].mean(axis=(1, 2)) + 0.35 * errors.mean(axis=(1, 2))
        return score, u, v

    offsets = np.arange(-(radius // stride), radius // stride + 1) * stride
    score, dx, dy = candidates(*np.meshgrid(offsets, offsets))
    peaks = []
    for _ in range(4):
        i = int(score.argmin())
        if not np.isfinite(score[i]):
            break
        peaks.append((dx[i], dy[i]))
        score[np.hypot(dx - dx[i], dy - dy[i]) <= separation] = np.inf
    fine = np.arange(-stride, stride + 1)
    u, v = np.meshgrid(fine, fine)
    centers = np.asarray(peaks)
    # Check modest zoom only near the shortlisted locations. Compare competing
    # subjects across scales before letting a match guide a new SAM prediction.
    refined = []
    for scale in (1.0, 0.875, 1.125, 0.75, 1.25):
        errors, du, dv = candidates(
            centers[:, 0, None] + u.ravel(), centers[:, 1, None] + v.ravel(), scale
        )
        refined.append((errors, du, dv, np.full_like(errors, scale)))
    score, dx, dy, scales = (np.concatenate(group) for group in zip(*refined, strict=True))
    best = int(score.argmin())
    far = np.hypot(dx - dx[best], dy - dy[best]) > separation
    # A clipped background halo changes edge scores slightly. Keep a margin
    # between the winner and any separate, similarly convincing subject.
    if score[best] > 24 or (far.any() and score[far].min() - score[best] < 8):
        return None
    x0, y0, nw, nh = geometry(scales[best])
    x0, y0 = x0 + dx[best], y0 + dy[best]
    patch = Image.fromarray(mask[top:bottom, left:right])
    moved = np.zeros_like(mask)
    moved[y0 : y0 + nh, x0 : x0 + nw] = np.asarray(patch.resize((nw, nh), Image.Resampling.NEAREST))
    return moved


def agrees(mask, reference):
    """A search hit only guides SAM. Its measured foreground must agree in both directions."""
    return int((reference & mask).sum()) >= 0.45 * max(int(reference.sum()), int(mask.sum()))


def appearance(image, mask):
    """Sample only the current foreground. Keep this descriptor in memory for one step."""
    pixels = np.asarray(image)[mask]
    return pixels[:: max(1, len(pixels) // 512)].mean(axis=0)


def bounds(mask):
    y, x = np.nonzero(mask)
    return [float(x.min()), float(y.min()), float(x.max() + 1), float(y.max() + 1)]


def predict(runtime, frames, request, seed=None):
    """Recover failed associations per frame. Only publish measured SAM predictions."""
    import torch

    processor, model, device = runtime
    width, height = frames[0][3].size
    x, y, r, b = request["box"]
    args = {"input_boxes": [[[x * width, y * height, r * width, b * height]]]}
    points = request["points"]
    if points:
        args["input_points"] = [[[[p[0] * width, p[1] * height] for p in points]]]
        args["input_labels"] = [[[int(p[2]) for p in points]]]
    if seed is not None:
        if seed.shape != (height, width):
            raise ValueError("Mask geometry changed")
        args = {"input_masks": seed}
    last = seed
    offset = 0
    last_color = appearance(frames[0][3], seed) if seed is not None else None
    retried = False
    reference = None
    with torch.inference_mode():
        stream = propagate(processor, model, frames, args, device, torch.float32)
        index = 0
        while index < len(frames):
            output = next(stream, None)
            if output is None or index != offset + int(output.frame_idx):
                raise ValueError("Incomplete prediction")
            if index == offset and "input_masks" in args:
                # This frame is an already validated overlap, never emit it twice.
                index += 1
                continue
            ms, stop, pts, image = frames[index]
            logits = processor.post_process_masks(
                [output.pred_masks], original_sizes=[[height, width]], binarize=False
            )[0]
            scores = logits.float().cpu().numpy().reshape(height, width)
            if not np.isfinite(scores).all():
                raise ValueError("Invalid mask output")
            mask = scores > 0
            visible = output.object_score_logits.item() > 0 and int(mask.sum()) >= 4
            color = appearance(image, mask) if visible else None
            # A similarly sized object can replace the subject without moving the box.
            consistent = visible and (last_color is None or np.abs(color - last_color).mean() <= 55)
            if reference is not None:
                if not consistent or not agrees(mask, reference):
                    return
            elif not (consistent and plausible(mask, last, request["box"])):
                if last is None or retried:
                    return
                reference = relocated(frames[index - 1][3], image, last)
                if reference is None or not (consistent and agrees(mask, reference)):
                    stream.close()
                    if reference is not None:
                        # Ask SAM to segment the current image again at the measured match.
                        offset = index
                        args = {"input_boxes": [[bounds(reference)]]}
                    else:
                        # One temporal retry for this frame, unless already starting from it.
                        if offset == index - 1 and "input_masks" in args:
                            return
                        offset = index - 1
                        index = offset
                        args = {"input_masks": last}
                    retried = True
                    stream = propagate(
                        processor, model, frames[offset:], args, device, torch.float32
                    )
                    continue
            reference = None
            retried = False
            last_color = color
            left, top, right, bottom = bounds(mask)
            box = [left / width, top / height, right / width, bottom / height]
            yield {"at": ms, "end": stop, "pts": str(pts), "png": encode(mask), "box": box}, mask
            last = mask
            index += 1


def chunks(path, request, runtime):
    """A follow job holds one model and one bounded clip, in either direction."""
    at = request["at_ms"]
    reverse = request["reverse"]
    seed = None
    while True:
        frames, tb, reason = window(path, at, request["duration_ms"], reverse)
        if seed is not None and frames[0][0] != at:
            raise ValueError("Discontinuous mask window")
        expected = len(frames) - int(seed is not None)
        rows = []
        if expected:
            for row, measured in predict(runtime, frames, request, seed):
                seed = measured
                rows.append(row)
                print(f"frames {len(rows)} {expected}", flush=True)
        if len(rows) != expected:
            reason = "lost"
        if rows:
            yield {
                "device": runtime[2],
                "tb": tb,
                "reason": reason,
                "frames": rows[::-1] if reverse else rows,
            }
        if not rows or not request.get("follow") or reason in ("lost", "cut", "gap"):
            yield {"done": reason}
            return
        at = rows[-1]["at"]


def infer(path, request):
    return next(chunks(path, request, load_model()))


if __name__ == "__main__":
    for chunk in chunks(sys.argv[1], json.load(sys.stdin), load_model()):
        print(json.dumps(chunk, allow_nan=False, separators=(",", ":")), flush=True)
