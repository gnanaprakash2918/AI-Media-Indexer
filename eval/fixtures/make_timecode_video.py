from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path


def build_vfr_timecode_video(
    output_path: Path,
    duration_s: float = 12.0,
    fps_pattern: tuple[float, ...] = (15.0, 30.0, 24.0),
) -> Path:
    """Generate a deterministic VFR MP4 with burned-in HH:MM:SS.mmm timecode and moving target box.

    Uses FFmpeg lavfi so it runs without needing heavy Python image dependencies.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Alternate frame rates via setpts/fps filter and burn PTS timecode + moving red box
    vf = (
        "drawbox=x='mod(t*80,w-80)':y='h/2-40':w=80:h=80:color=red@0.85:t=fill,"
        "drawtext=text='%{pts\\:hms}':x=(w-tw)/2:y=40:fontsize=36:fontcolor=white:"
        "box=1:boxcolor=black@0.75:boxborderw=8,"
        "setpts='PTS*(1+0.15*sin(T))'"
    )
    # Audio: 440Hz beep during [2s,4s) and [7s,9s), silent otherwise
    af = (
        "volume='if(between(t,2,4)+between(t,7,9),0.4,0.0)':eval=frame"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=#1e293b:s=640x360:d={duration_s}:r={fps_pattern[1]}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=16000:duration={duration_s}",
        "-vf",
        vf,
        "-af",
        af,
        "-vsync",
        "vfr",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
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
