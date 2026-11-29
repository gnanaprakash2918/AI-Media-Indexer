from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def format_timecode(ms: int) -> str:
    """Format integer milliseconds as HH:MM:SS.mmm."""
    total_seconds, millis = divmod(max(0, ms), 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def make_timecode_video(output_path: Path, duration_s: int = 2, fps: int = 1) -> Path:
    """Generate a synthetic MP4 with burned-in timecode if ffmpeg is available,
    otherwise write a deterministic timecode manifest stub for CI/unit tests.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=320x240:r={fps}:d={duration_s}",
            "-vf",
            "drawtext=text='%{pts\\:hms}':fontcolor=white:fontsize=24:x=(w-text_w)/2:y=(h-text_h)/2",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path

    lines = [format_timecode(sec * 1000) for sec in range(duration_s)]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    make_timecode_video(Path("eval/fixtures/timecode_sample.mp4"))
