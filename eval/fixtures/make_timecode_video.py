from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _fmt_hms(ms: int) -> str:
    total_s, rem_ms = divmod(max(0, ms), 1000)
    hours, rem_s = divmod(total_s, 3600)
    minutes, seconds = divmod(rem_s, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{rem_ms:03d}"


def build_vfr_timecode_video(
    output_path: Path,
    duration_s: float = 12.0,
    fps_pattern: tuple[float, ...] = (15.0, 30.0, 24.0),
) -> Path:
    """Generate a deterministic VFR MP4 with burned-in HH:MM:SS.mmm timecode and moving target box."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640, 360
    total_ms = int(round(duration_s * 1000))
    font = ImageFont.load_default(size=28)

    with av.open(str(output_path), mode="w") as container:
        v_stream = container.add_stream("libx264", rate=30)
        v_stream.cctx.width = width
        v_stream.cctx.height = height
        v_stream.cctx.pix_fmt = "yuv420p"
        v_stream.cctx.time_base = Fraction(1, 1000)
        v_stream.time_base = Fraction(1, 1000)

        a_stream = container.add_stream("aac", rate=16000)
        a_stream.cctx.layout = "mono"
        a_stream.cctx.time_base = Fraction(1, 16000)
        a_stream.time_base = Fraction(1, 16000)

        # Write VFR video frames using alternating frame durations from fps_pattern
        t_ms = 0
        frame_idx = 0
        while t_ms < total_ms:
            img = Image.new("RGB", (width, height), (30, 41, 59))
            draw = ImageDraw.Draw(img)

            # Moving red tracked-entity box
            box_x = int(((t_ms / 1000.0) * 80) % (width - 80))
            box_y = height // 2 - 40
            draw.rectangle([box_x, box_y, box_x + 80, box_y + 80], fill=(239, 68, 68))

            # Burned-in normalized PTS timecode
            label = _fmt_hms(t_ms)
            draw.rectangle([width // 2 - 120, 28, width // 2 + 120, 72], fill=(15, 23, 42))
            draw.text((width // 2 - 102, 34), label, fill=(255, 255, 255), font=font)

            v_frame = av.VideoFrame.from_image(img)
            v_frame.pts = t_ms
            v_frame.time_base = Fraction(1, 1000)
            for pkt in v_stream.encode(v_frame):
                container.mux(pkt)

            step_fps = fps_pattern[frame_idx % len(fps_pattern)]
            t_ms += max(1, int(round(1000.0 / step_fps)))
            frame_idx += 1

        for pkt in v_stream.encode():
            container.mux(pkt)

        # Write 16kHz mono audio with 440Hz beeps during [2s, 4s) and [7s, 9s)
        sample_rate = 16000
        total_samples = int(round(duration_s * sample_rate))
        t_arr = np.arange(total_samples, dtype=np.float32) / sample_rate
        envelope = (
            ((t_arr >= 2.0) & (t_arr < 4.0)) | ((t_arr >= 7.0) & (t_arr < 9.0))
        ).astype(np.float32)
        samples = (0.4 * envelope * np.sin(2.0 * np.pi * 440.0 * t_arr)).astype(np.float32)

        chunk_samples = 1024
        for offset in range(0, total_samples, chunk_samples):
            chunk = samples[offset : offset + chunk_samples]
            a_frame = av.AudioFrame.from_ndarray(chunk[np.newaxis, :], format="fltp", layout="mono")
            a_frame.sample_rate = sample_rate
            a_frame.pts = offset
            for pkt in a_stream.encode(a_frame):
                container.mux(pkt)

        for pkt in a_stream.encode():
            container.mux(pkt)

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate VFR burned-in timecode fixture")
    parser.add_argument("--out", type=Path, default=Path("data/fixtures/vfr_timecode.mp4"))
    parser.add_argument("--duration", type=float, default=12.0)
    args = parser.parse_args()
    path = build_vfr_timecode_video(args.out, duration_s=args.duration)
    print(f"Generated fixture: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
