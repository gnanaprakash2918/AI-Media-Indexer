from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import Video
from packages.core.db.repos.chunk_repo import ChunkSpec, enqueue_chunks

CHUNK_DURATION_MS = 10 * 60 * 1000
CHUNK_OVERLAP_MS = 5 * 1000
SPRITE_INTERVAL_S = 5
SPRITE_COLS = 10
SPRITE_ROWS = 10
SPRITE_TILES_PER_SHEET = SPRITE_COLS * SPRITE_ROWS


class StageObjectStore(Protocol):
    async def put_file(
        self, key: str, src_path: Path | str, content_type: str = "application/octet-stream"
    ) -> None: ...
    async def get_file(self, key: str, dst_path: Path | str) -> Path: ...
    async def put_object(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None: ...
    async def get_object(self, key: str) -> bytes: ...


@dataclass(frozen=True, slots=True)
class ProbeMetadata:
    duration_ms: int
    start_time_ms: int
    rotation: int
    audio_track_count: int
    video_track_count: int
    fps: float | None
    width: int | None
    height: int | None
    sha256: str
    container_tags: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Stage0Result:
    video_id: UUID
    probe: ProbeMetadata
    proxy_key: str
    wav_key: str | None
    sprites_vtt_key: str
    sprite_sheet_keys: list[str]
    enqueued_chunks: int


def _resolve_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    env_override = os.environ.get(f"{name.upper()}_BIN")
    if env_override and Path(env_override).is_file():
        return env_override
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.is_dir():
                matches = sorted(winget_root.glob(f"Gyan.FFmpeg*/**/bin/{name}.exe"))
                if matches:
                    return str(matches[0])
    raise FileNotFoundError(f"Required binary {name!r} was not found on PATH")


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_fps(raw_rate: str | None) -> float | None:
    if not raw_rate or raw_rate == "0/0":
        return None
    if "/" in raw_rate:
        num_s, den_s = raw_rate.split("/", 1)
        num, den = float(num_s), float(den_s)
        return round(num / den, 4) if den > 0 else None
    return round(float(raw_rate), 4)


def _extract_rotation(video_stream: dict[str, Any]) -> int:
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        return round(float(tags["rotate"])) % 360
    for item in video_stream.get("side_data_list") or []:
        if "rotation" in item:
            return round(float(item["rotation"])) % 360
    return 0


def probe_media(input_path: Path) -> ProbeMetadata:
    """Run ffprobe and compute SHA-256 for a local media file."""
    ffprobe = _resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)

    fmt = payload.get("format") or {}
    streams: list[dict[str, Any]] = payload.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    raw_dur = fmt.get("duration")
    if raw_dur is None and video_streams:
        raw_dur = video_streams[0].get("duration")
    if raw_dur is None and audio_streams:
        raw_dur = audio_streams[0].get("duration")
    duration_ms = max(0, round(float(raw_dur or 0.0) * 1000))
    start_time_ms = round(float(fmt.get("start_time") or 0.0) * 1000)

    v0 = video_streams[0] if video_streams else {}
    rotation = _extract_rotation(v0) if v0 else 0
    fps = _parse_fps(v0.get("avg_frame_rate") or v0.get("r_frame_rate")) if v0 else None
    width = int(v0["width"]) if v0.get("width") is not None else None
    height = int(v0["height"]) if v0.get("height") is not None else None

    return ProbeMetadata(
        duration_ms=duration_ms,
        start_time_ms=start_time_ms,
        rotation=rotation,
        audio_track_count=len(audio_streams),
        video_track_count=len(video_streams),
        fps=fps,
        width=width,
        height=height,
        sha256=compute_sha256(input_path),
        container_tags=dict(fmt.get("tags") or {}),
    )


def _format_vtt_time(ms: int) -> str:
    total_seconds, millis = divmod(max(0, ms), 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def build_sprites_vtt(
    duration_ms: int,
    sheet_filenames: list[str],
    tile_width: int,
    tile_height: int,
    *,
    interval_s: int = SPRITE_INTERVAL_S,
    cols: int = SPRITE_COLS,
    rows: int = SPRITE_ROWS,
) -> str:
    """Build WebVTT sprite coordinate map matching generated 10x10 sheets."""
    lines = ["WEBVTT", ""]
    if duration_ms <= 0 or not sheet_filenames:
        return "\n".join(lines)

    interval_ms = interval_s * 1000
    tiles_per_sheet = cols * rows
    total_tiles = max(1, math.ceil(duration_ms / interval_ms))

    for idx in range(total_tiles):
        start_ms = idx * interval_ms
        end_ms = min((idx + 1) * interval_ms, duration_ms)
        if end_ms <= start_ms:
            continue
        sheet_idx = idx // tiles_per_sheet
        if sheet_idx >= len(sheet_filenames):
            break
        pos = idx % tiles_per_sheet
        row, col = divmod(pos, cols)
        x = col * tile_width
        y = row * tile_height
        lines.append(f"{_format_vtt_time(start_ms)} --> {_format_vtt_time(end_ms)}")
        lines.append(f"{sheet_filenames[sheet_idx]}#xywh={x},{y},{tile_width},{tile_height}")
        lines.append("")

    return "\n".join(lines)


def _probe_image_dimensions(image_path: Path) -> tuple[int, int]:
    ffprobe = _resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        str(image_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    streams = json.loads(proc.stdout).get("streams") or []
    if not streams:
        return 1600, 900
    return int(streams[0]["width"]), int(streams[0]["height"])


def transcode_stage0_artifacts(
    input_path: Path,
    work_dir: Path,
    probe: ProbeMetadata,
) -> tuple[Path, Path | None, list[Path], Path]:
    """Generate 360p CFR proxy, 16 kHz mono WAV, 10x10 sprite sheets, and .vtt map."""
    ffmpeg = _resolve_binary("ffmpeg")
    work_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = work_dir / "proxy.mp4"
    wav_path: Path | None = work_dir / "audio.wav" if probe.audio_track_count > 0 else None
    sprite_pattern = work_dir / "sprites_%04d.jpg"

    cmd = [ffmpeg, "-y", "-i", str(input_path)]
    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-vf",
            "scale=-2:360,fps=30",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-force_key_frames",
            "expr:gte(t,n_forced*1)",
            "-movflags",
            "+faststart",
        ]
    )
    if probe.audio_track_count > 0:
        cmd.extend(["-map", "0:a:0", "-c:a", "aac", "-b:a", "96k"])
    else:
        cmd.append("-an")
    cmd.append(str(proxy_path))

    if wav_path is not None:
        cmd.extend(
            [
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ]
        )

    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-vf",
            "fps=1/5,scale=160:-1,tile=10x10",
            "-q:v",
            "5",
            str(sprite_pattern),
        ]
    )
    subprocess.run(cmd, check=True, capture_output=True)

    sheet_paths = sorted(work_dir.glob("sprites_*.jpg"))
    if sheet_paths:
        sheet_w, sheet_h = _probe_image_dimensions(sheet_paths[0])
        tile_w = max(1, sheet_w // SPRITE_COLS)
        tile_h = max(1, sheet_h // SPRITE_ROWS)
    else:
        tile_w, tile_h = 160, 90

    vtt_text = build_sprites_vtt(
        probe.duration_ms,
        [p.name for p in sheet_paths],
        tile_w,
        tile_h,
    )
    vtt_path = work_dir / "sprites.vtt"
    vtt_path.write_text(vtt_text, encoding="utf-8")
    return proxy_path, wav_path, sheet_paths, vtt_path


def compute_chunk_windows(
    duration_ms: int,
    *,
    chunk_ms: int = CHUNK_DURATION_MS,
    overlap_ms: int = CHUNK_OVERLAP_MS,
) -> list[tuple[int, int, int]]:
    """Compute (chunk_idx, start_ms, end_ms) windows with fixed overlap."""
    if duration_ms <= 0:
        return [(0, 0, 0)]
    if overlap_ms >= chunk_ms:
        raise ValueError("overlap_ms must be smaller than chunk_ms")

    windows: list[tuple[int, int, int]] = []
    start = 0
    idx = 0
    while start < duration_ms:
        end = min(start + chunk_ms, duration_ms)
        windows.append((idx, start, end))
        if end >= duration_ms:
            break
        start = end - overlap_ms
        idx += 1
    return windows


async def run_stage0_proxy(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    *,
    source_key: str | None = None,
    stage_version: str = "1",
    priority: int = 0,
    chunk_ms: int = CHUNK_DURATION_MS,
    overlap_ms: int = CHUNK_OVERLAP_MS,
) -> Stage0Result:
    """Execute Stage 0 for a video: probe, transcode proxy/WAV/sprites, upload, and enqueue chunks."""
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    resolved_source_key = source_key or video.source_uri
    if not resolved_source_key:
        raise ValueError(f"Video {video_id} has no source_uri/source_key")

    suffix = Path(resolved_source_key).suffix or ".mp4"
    with tempfile.TemporaryDirectory(prefix=f"s0_{video_id}_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        local_source = tmp_dir / f"source{suffix}"
        await object_store.get_file(resolved_source_key, local_source)

        probe = await asyncio.to_thread(probe_media, local_source)
        out_dir = tmp_dir / "out"
        proxy_path, wav_path, sheet_paths, vtt_path = await asyncio.to_thread(
            transcode_stage0_artifacts,
            local_source,
            out_dir,
            probe,
        )

        prefix = f"videos/{video_id}"
        proxy_key = f"{prefix}/proxy.mp4"
        await object_store.put_file(proxy_key, proxy_path, content_type="video/mp4")

        wav_key: str | None = None
        if wav_path is not None and wav_path.exists():
            wav_key = f"{prefix}/audio.wav"
            await object_store.put_file(wav_key, wav_path, content_type="audio/wav")

        sheet_keys: list[str] = []
        for sheet in sheet_paths:
            sheet_key = f"{prefix}/sprites/{sheet.name}"
            await object_store.put_file(sheet_key, sheet, content_type="image/jpeg")
            sheet_keys.append(sheet_key)

        sprites_vtt_key = f"{prefix}/sprites/sprites.vtt"
        await object_store.put_file(sprites_vtt_key, vtt_path, content_type="text/vtt")

    from apps.worker.cctv.wall_clock import extract_camera_id, extract_wall_clock_start

    wall_clock_dt, wall_clock_src = extract_wall_clock_start(
        container_tags=probe.container_tags,
        filename=video.title or resolved_source_key,
    )
    resolved_camera_id = video.camera_id or extract_camera_id(
        video.title or resolved_source_key, probe.container_tags
    )
    modality_flags: dict[str, Any] = {
        **(video.modality_flags or {}),
        "has_video": probe.video_track_count > 0,
        "has_audio": probe.audio_track_count > 0,
        "audio_track_count": probe.audio_track_count,
        "rotation": probe.rotation,
        "start_time_ms": probe.start_time_ms,
        **({"wall_clock_source": wall_clock_src} if wall_clock_src else {}),
    }
    await session.execute(
        update(Video)
        .where(Video.id == video_id)
        .values(
            content_hash=probe.sha256,
            duration_ms=probe.duration_ms,
            fps=probe.fps,
            width=probe.width,
            height=probe.height,
            proxy_key=proxy_key,
            wav_key=wav_key,
            sprites_key=sprites_vtt_key,
            captured_at=video.captured_at or wall_clock_dt,
            camera_id=resolved_camera_id,
            modality_flags=modality_flags,
            status="chunked",
        )
    )

    windows = compute_chunk_windows(
        probe.duration_ms, chunk_ms=chunk_ms, overlap_ms=overlap_ms
    )
    chunk_specs: list[ChunkSpec] = []
    for idx, start_ms, end_ms in windows:
        if probe.video_track_count > 0:
            chunk_specs.append(
                ChunkSpec(
                    chunk_idx=idx,
                    stage="s1a_visual",
                    stage_version=stage_version,
                    priority=priority,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            )
        if probe.audio_track_count > 0:
            chunk_specs.append(
                ChunkSpec(
                    chunk_idx=idx,
                    stage="s1b_audio",
                    stage_version=stage_version,
                    priority=priority,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            )

    inserted = await enqueue_chunks(session, video_id, chunk_specs)
    return Stage0Result(
        video_id=video_id,
        probe=probe,
        proxy_key=proxy_key,
        wav_key=wav_key,
        sprites_vtt_key=sprites_vtt_key,
        sprite_sheet_keys=sheet_keys,
        enqueued_chunks=len(inserted),
    )


__all__ = [
    "CHUNK_DURATION_MS",
    "CHUNK_OVERLAP_MS",
    "ProbeMetadata",
    "Stage0Result",
    "build_sprites_vtt",
    "compute_chunk_windows",
    "compute_sha256",
    "probe_media",
    "run_stage0_proxy",
    "transcode_stage0_artifacts",
]
