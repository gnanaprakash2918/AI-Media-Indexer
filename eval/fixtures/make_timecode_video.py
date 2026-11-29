from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def format_timecode(ms: int) -> str:
    """Format integer milliseconds as HH:MM:SS.mmm."""
    total_seconds, millis = divmod(max(0, ms), 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _resolve_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    env_override = os.environ.get("FFMPEG_BIN")
    if env_override and Path(env_override).is_file():
        return env_override
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.is_dir():
                matches = sorted(winget_root.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"))
                if matches:
                    return str(matches[0])
    return None


def _resolve_drawtext_fontfile() -> str | None:
    if os.name == "nt":
        for candidate in (
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/consola.ttf"),
            Path("C:/Windows/Fonts/segoeui.ttf"),
        ):
            if candidate.is_file():
                # Escape drive colon for ffmpeg drawtext filter syntax
                return str(candidate).replace("\\", "/").replace(":", "\\:")
    for candidate in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def make_timecode_video(
    output_path: Path,
    duration_s: int = 2,
    fps: int = 1,
    *,
    width: int = 320,
    height: int = 240,
    fontsize: int = 24,
) -> Path:
    """Generate a synthetic MP4 with burned-in timecode if ffmpeg is available,
    otherwise write a deterministic timecode manifest stub for CI/unit tests.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _resolve_ffmpeg()
    if ffmpeg is not None:
        fontfile = _resolve_drawtext_fontfile()
        font_opt = f"fontfile='{fontfile}':" if fontfile else ""
        vf = (
            f"drawtext={font_opt}text='%{{pts\\:hms}}':"
            f"fontcolor=white:fontsize={fontsize}:x=(w-text_w)/2:y=(h-text_h)/2"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r={fps}:d={duration_s}",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path

    lines = [format_timecode(sec * 1000) for sec in range(duration_s)]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    make_timecode_video(Path("eval/fixtures/timecode_sample.mp4"))
