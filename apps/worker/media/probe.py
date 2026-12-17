from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image


@dataclass(frozen=True, slots=True)
class ProbeMetadata:
    duration_ms: int
    start_time_ms: int
    source_fps: float | None
    width: int | None
    height: int | None
    rotation_deg: int
    has_video: bool
    has_audio: bool
    video_codec: str | None
    audio_codec: str | None
    is_vfr: bool


def _parse_fraction(raw: str | None) -> float | None:
    if not raw or raw in {"0/0", "N/A"}:
        return None
    try:
        val = float(Fraction(raw))
        return val if val > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _extract_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(tags["rotate"]) % 360
        except (TypeError, ValueError):
            pass
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return int(side["rotation"]) % 360
            except (TypeError, ValueError):
                pass
    return 0


async def probe_media(path: Path | str) -> ProbeMetadata:
    """Probe media streams asynchronously using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-print_format",
        "json",
        str(path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {stderr.decode(errors='replace')}")

    data = json.loads(stdout.decode("utf-8"))
    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_s = float(fmt.get("duration") or 0.0)
    if duration_s <= 0.0 and v_stream and v_stream.get("duration"):
        duration_s = float(v_stream["duration"])
    if duration_s <= 0.0 and a_stream and a_stream.get("duration"):
        duration_s = float(a_stream["duration"])

    start_time_s = float(fmt.get("start_time") or 0.0)
    avg_fps = _parse_fraction(v_stream.get("avg_frame_rate")) if v_stream else None
    r_fps = _parse_fraction(v_stream.get("r_frame_rate")) if v_stream else None
    is_vfr = bool(avg_fps and r_fps and abs(avg_fps - r_fps) / max(avg_fps, r_fps) > 0.02)

    return ProbeMetadata(
        duration_ms=max(1, int(round(duration_s * 1000))),
        start_time_ms=int(round(start_time_s * 1000)),
        source_fps=avg_fps or r_fps,
        width=int(v_stream["width"]) if v_stream and v_stream.get("width") else None,
        height=int(v_stream["height"]) if v_stream and v_stream.get("height") else None,
        rotation_deg=_extract_rotation(v_stream) if v_stream else 0,
        has_video=v_stream is not None,
        has_audio=a_stream is not None,
        video_codec=v_stream.get("codec_name") if v_stream else None,
        audio_codec=a_stream.get("codec_name") if a_stream else None,
        is_vfr=is_vfr,
    )


def read_frame_pts_ms(path: Path | str, *, max_frames: int | None = None) -> list[int]:
    """Read normalized presentation timestamps [ms] from actual video frames (VFR-safe)."""
    timestamps: list[int] = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            return timestamps
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin_ms: int | None = None
        for idx, frame in enumerate(container.decode(video=0)):
            if frame.pts is not None:
                pts_ms = int(round(frame.pts * time_base * 1000))
                if origin_ms is None:
                    origin_ms = pts_ms
                timestamps.append(max(0, pts_ms - origin_ms))
            if max_frames is not None and idx + 1 >= max_frames:
                break
    return timestamps


def compute_perceptual_hash(path: Path | str) -> str | None:
    """Compute a 64-bit dHash hex digest from a representative video frame."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        duration_pts = stream.duration
        if duration_pts:
            container.seek(int(duration_pts * 0.25), stream=stream, any_frame=False, backward=True)
        for frame in container.decode(video=0):
            img = frame.to_image().convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.uint8)
            diff = arr[:, 1:] > arr[:, :-1]
            bits = 0
            for bit in diff.flatten():
                bits = (bits << 1) | int(bit)
            return f"{bits:016x}"
    return None


def classify_domain(probe: ProbeMetadata, filename: str) -> str:
    """Heuristic domain classification (general, audio_only, cctv, lecture)."""
    if not probe.has_video and probe.has_audio:
        return "audio_only"
    lower = filename.lower()
    if any(tok in lower for tok in ("cctv", "cam_", "camera", "surveillance", "gate")):
        return "cctv"
    if any(tok in lower for tok in ("lecture", "slides", "webinar", "talk", "course")):
        return "lecture"
    return "general"
