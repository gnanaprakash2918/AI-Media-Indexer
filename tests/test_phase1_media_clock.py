from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi import HTTPException

from apps.api.routes.media import parse_byte_range
from apps.worker.media import (
    build_proxy_and_assets,
    classify_domain,
    compute_perceptual_hash,
    probe_media,
    read_frame_pts_ms,
)
from apps.worker.stages.s0_proxy import build_chunk_specs
from eval.fixtures.make_timecode_video import build_vfr_timecode_video


def test_chunk_specs_cover_duration_without_gaps() -> None:
    specs = build_chunk_specs(25 * 60 * 1000)
    assert len(specs) == 3
    assert specs[0][1:3] == (0, 10 * 60 * 1000)
    assert specs[1][1:3] == (10 * 60 * 1000, 20 * 60 * 1000)
    assert specs[2][1:3] == (20 * 60 * 1000, 25 * 60 * 1000)
    assert specs[1][3] == 10 * 60 * 1000 - 5000


def test_parse_byte_range() -> None:
    assert parse_byte_range("bytes=0-99", 1000) == (0, 99)
    assert parse_byte_range("bytes=500-", 1000) == (500, 999)
    assert parse_byte_range("bytes=-100", 1000) == (900, 999)
    with pytest.raises(HTTPException) as exc:
        parse_byte_range("bytes=1000-1100", 1000)
    assert exc.value.status_code == 416


@pytest.mark.asyncio
async def test_vfr_clock_and_proxy_end_to_end(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed on PATH")

    src = tmp_path / "vfr_sample.mp4"
    build_vfr_timecode_video(src, duration_s=4.0)

    probe = await probe_media(src)
    assert probe.has_video is True
    assert probe.has_audio is True
    assert 3500 <= probe.duration_ms <= 5000

    pts_list = read_frame_pts_ms(src, max_frames=30)
    assert len(pts_list) > 5
    assert pts_list == sorted(pts_list)

    phash = compute_perceptual_hash(src)
    assert phash is not None and len(phash) == 16
    assert classify_domain(probe, "gate_cam_01.mp4") == "cctv"

    artifacts = await build_proxy_and_assets(src, tmp_path / "out", probe, sprite_interval_s=1)
    assert artifacts.proxy_path is not None and artifacts.proxy_path.exists()
    assert artifacts.audio_path is not None and artifacts.audio_path.exists()
    assert artifacts.sprite_image_path is not None and artifacts.sprite_image_path.exists()
    assert artifacts.sprite_vtt_path is not None and "WEBVTT" in artifacts.sprite_vtt_path.read_text()
