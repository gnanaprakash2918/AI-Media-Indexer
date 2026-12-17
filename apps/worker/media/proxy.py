from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from apps.worker.media.probe import ProbeMetadata

SPRITE_COLS = 10
SPRITE_ROWS = 10
SPRITE_TILE_W = 160
SPRITE_TILE_H = 90


@dataclass(frozen=True, slots=True)
class ProxyArtifacts:
    proxy_path: Path | None
    audio_path: Path | None
    sprite_image_path: Path | None
    sprite_vtt_path: Path | None


def _fmt_vtt_time(ms: int) -> str:
    total_s, rem_ms = divmod(max(0, ms), 1000)
    hours, rem_s = divmod(total_s, 3600)
    minutes, seconds = divmod(rem_s, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{rem_ms:03d}"


async def _run_ffmpeg(cmd: list[str]) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr.decode(errors='replace')}")


async def build_proxy_and_assets(
    source_path: Path,
    work_dir: Path,
    probe: ProbeMetadata,
    *,
    sprite_interval_s: int = 5,
) -> ProxyArtifacts:
    """Normalize timestamps, build seek-friendly proxy + 16kHz audio + WebVTT sprites."""
    work_dir.mkdir(parents=True, exist_ok=True)
    proxy_path: Path | None = None
    audio_path: Path | None = None
    sprite_image_path: Path | None = None
    sprite_vtt_path: Path | None = None

    tasks: list[asyncio.Task[None]] = []

    if probe.has_video:
        proxy_path = work_dir / "proxy.mp4"
        proxy_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(source_path),
            "-vf",
            "scale='min(1280,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-g",
            "24",
            "-keyint_min",
            "24",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(proxy_path),
        ]
        tasks.append(asyncio.create_task(_run_ffmpeg(proxy_cmd)))

    if probe.has_audio:
        audio_path = work_dir / "audio_16k.wav"
        audio_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(source_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
        tasks.append(asyncio.create_task(_run_ffmpeg(audio_cmd)))

    if tasks:
        await asyncio.gather(*tasks)

    if probe.has_video and proxy_path and proxy_path.exists():
        sprite_image_path, sprite_vtt_path = await _build_sprites(
            proxy_path,
            work_dir,
            duration_ms=probe.duration_ms,
            interval_s=sprite_interval_s,
        )

    return ProxyArtifacts(
        proxy_path=proxy_path,
        audio_path=audio_path,
        sprite_image_path=sprite_image_path,
        sprite_vtt_path=sprite_vtt_path,
    )


async def _build_sprites(
    video_path: Path,
    work_dir: Path,
    *,
    duration_ms: int,
    interval_s: int,
) -> tuple[Path | None, Path | None]:
    frames_dir = work_dir / "sprite_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    effective_interval = max(1, interval_s)
    if duration_ms < effective_interval * 1000:
        effective_interval = 1

    await _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps=1/{effective_interval},scale={SPRITE_TILE_W}:{SPRITE_TILE_H}",
            str(frames_dir / "tile_%05d.jpg"),
        ]
    )

    tiles = sorted(frames_dir.glob("tile_*.jpg"))
    if not tiles:
        return None, None

    cols = min(SPRITE_COLS, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * SPRITE_TILE_W, rows * SPRITE_TILE_H))

    vtt_lines = ["WEBVTT", ""]
    for idx, tile_path in enumerate(tiles):
        col = idx % cols
        row = idx // cols
        x = col * SPRITE_TILE_W
        y = row * SPRITE_TILE_H
        with Image.open(tile_path) as im:
            sheet.paste(im.convert("RGB"), (x, y))
        start_ms = idx * effective_interval * 1000
        end_ms = min(duration_ms, (idx + 1) * effective_interval * 1000)
        if end_ms <= start_ms:
            end_ms = start_ms + 1000
        vtt_lines.append(f"{_fmt_vtt_time(start_ms)} --> {_fmt_vtt_time(end_ms)}")
        vtt_lines.append(f"sprites.jpg#xywh={x},{y},{SPRITE_TILE_W},{SPRITE_TILE_H}")
        vtt_lines.append("")

    sprite_image = work_dir / "sprites.jpg"
    sprite_vtt = work_dir / "sprites.vtt"
    sheet.save(sprite_image, format="JPEG", quality=82)
    sprite_vtt.write_text("\n".join(vtt_lines), encoding="utf-8")
    return sprite_image, sprite_vtt
