from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True, slots=True)
class RedactRegion:
    x1: float
    y1: float
    x2: float
    y2: float
    start_ms: int | None = None
    end_ms: int | None = None


def apply_region_redaction(
    img: Image.Image,
    regions: Sequence[RedactRegion],
    *,
    mode: str = "blur",
) -> Image.Image:
    """Apply Gaussian blur, pixelation, or solid fill over normalized regions."""
    if not regions:
        return img
    out = img.copy()
    w, h = out.size
    for reg in regions:
        px1 = max(0, min(w - 1, int(round(reg.x1 * w))))
        py1 = max(0, min(h - 1, int(round(reg.y1 * h))))
        px2 = max(px1 + 1, min(w, int(round(reg.x2 * w))))
        py2 = max(py1 + 1, min(h, int(round(reg.y2 * h))))
        crop = out.crop((px1, py1, px2, py2))
        if mode == "pixelate":
            cw, ch = max(2, (px2 - px1) // 14), max(2, (py2 - py1) // 14)
            crop = crop.resize((cw, ch), Image.Resampling.NEAREST).resize(
                (px2 - px1, py2 - py1), Image.Resampling.NEAREST
            )
        elif mode == "solid":
            crop = Image.new("RGB", (px2 - px1, py2 - py1), (15, 23, 42))
        else:
            crop = crop.filter(ImageFilter.GaussianBlur(radius=14))
        out.paste(crop, (px1, py1))
    return out


async def export_clip_with_redaction(
    src_path: Path,
    dst_path: Path,
    *,
    start_ms: int,
    end_ms: int,
    regions: Sequence[RedactRegion] = (),
    redaction_mode: str = "blur",
    fast_copy: bool = False,
) -> Path:
    """Export trimmed clip [start_ms, end_ms) with optional PII/region redaction."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    start_s = max(0.0, start_ms / 1000.0)
    duration_s = max(0.1, (end_ms - start_ms) / 1000.0)

    if not regions:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-i",
            str(src_path),
            "-t",
            f"{duration_s:.3f}",
        ]
        if fast_copy:
            cmd += ["-c", "copy"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "aac"]
        cmd.append(str(dst_path))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"Export ffmpeg failed: {stderr.decode(errors='replace')}")
        return dst_path

    # Frame-level redaction via PyAV + Pillow
    def _redact_sync() -> None:
        with av.open(str(src_path)) as in_c, av.open(str(dst_path), mode="w") as out_c:
            v_in = in_c.streams.video[0]
            fps = float(v_in.average_rate or 24)
            v_out = out_c.add_stream("libx264", rate=round(fps))
            v_out.cctx.width = v_in.codec_context.width
            v_out.cctx.height = v_in.codec_context.height
            v_out.cctx.pix_fmt = "yuv420p"

            tb = float(v_in.time_base)
            seek_pts = int((start_ms / 1000.0) / tb)
            in_c.seek(max(0, seek_pts), stream=v_in, any_frame=False, backward=True)
            for frame in in_c.decode(video=0):
                if frame.pts is None:
                    continue
                ts_ms = int(round(frame.pts * tb * 1000))
                if ts_ms < start_ms:
                    continue
                if ts_ms >= end_ms:
                    break
                active_regs = [
                    r
                    for r in regions
                    if (r.start_ms is None or ts_ms >= r.start_ms)
                    and (r.end_ms is None or ts_ms <= r.end_ms)
                ]
                pil_img = apply_region_redaction(
                    frame.to_image().convert("RGB"), active_regs, mode=redaction_mode
                )
                out_frame = av.VideoFrame.from_image(pil_img)
                for pkt in v_out.encode(out_frame):
                    out_c.mux(pkt)
            for pkt in v_out.encode():
                out_c.mux(pkt)

    await asyncio.to_thread(_redact_sync)
    return dst_path
