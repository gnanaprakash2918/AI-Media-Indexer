from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.media import (
    build_proxy_and_assets,
    classify_domain,
    compute_perceptual_hash,
    probe_media,
)
from packages.core.config import ModelManifest, Settings
from packages.core.db import Chunk, MediaAsset, StageRun, Video, enqueue_stage_run
from packages.core.storage import ObjectStore

CHUNK_DURATION_MS = 10 * 60 * 1000
CHUNK_OVERLAP_MS = 5 * 1000


def build_chunk_specs(duration_ms: int) -> list[tuple[int, int, int, int, int]]:
    """Return (chunk_index, start_ms, end_ms, overlap_start_ms, overlap_end_ms)."""
    specs: list[tuple[int, int, int, int, int]] = []
    start = 0
    idx = 0
    while start < duration_ms:
        end = min(duration_ms, start + CHUNK_DURATION_MS)
        ov_start = max(0, start - CHUNK_OVERLAP_MS)
        ov_end = min(duration_ms, end + CHUNK_OVERLAP_MS)
        specs.append((idx, start, end, ov_start, ov_end))
        start = end
        idx += 1
    return specs


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


async def run_s0_proxy(
    session: AsyncSession,
    object_store: ObjectStore,
    settings: Settings,
    run: StageRun,
) -> dict[str, Any]:
    """Probe media, normalize proxy/audio/sprites, and enqueue per-chunk indexing."""
    video = await session.scalar(select(Video).where(Video.id == run.video_id))
    if video is None:
        raise ValueError(f"Video {run.video_id} not found")

    orig_asset = await session.scalar(
        select(MediaAsset).where(
            MediaAsset.video_id == video.id,
            MediaAsset.asset_type == "original",
        )
    )
    if orig_asset is None:
        raise ValueError(f"Original asset missing for video {video.id}")

    with tempfile.TemporaryDirectory(prefix=f"ami_{video.id}_") as tmp:
        tmp_dir = Path(tmp)
        local_src = tmp_dir / Path(orig_asset.object_key).name
        await object_store.get_file(orig_asset.object_key, local_src)

        probe = await probe_media(local_src)
        phash = compute_perceptual_hash(local_src) if probe.has_video else None
        domain = classify_domain(probe, video.title)
        artifacts = await build_proxy_and_assets(local_src, tmp_dir / "out", probe)

        uploaded: list[tuple[str, str, str, Path]] = []
        if artifacts.proxy_path and artifacts.proxy_path.exists():
            uploaded.append(("proxy", f"videos/{video.id}/proxy.mp4", "video/mp4", artifacts.proxy_path))
        if artifacts.audio_path and artifacts.audio_path.exists():
            uploaded.append(("audio_16k", f"videos/{video.id}/audio_16k.wav", "audio/wav", artifacts.audio_path))
        if artifacts.sprite_image_path and artifacts.sprite_image_path.exists():
            uploaded.append(("sprite_sheet", f"videos/{video.id}/sprites.jpg", "image/jpeg", artifacts.sprite_image_path))
        if artifacts.sprite_vtt_path and artifacts.sprite_vtt_path.exists():
            uploaded.append(("sprite_vtt", f"videos/{video.id}/sprites.vtt", "text/vtt", artifacts.sprite_vtt_path))

        for asset_type, key, mime, file_path in uploaded:
            await object_store.put_file(key, file_path)
            existing = await session.scalar(
                select(MediaAsset).where(
                    MediaAsset.video_id == video.id,
                    MediaAsset.asset_type == asset_type,
                    MediaAsset.object_key == key,
                )
            )
            if existing is None:
                session.add(
                    MediaAsset(
                        video_id=video.id,
                        asset_type=asset_type,
                        object_key=key,
                        mime_type=mime,
                        byte_size=file_path.stat().st_size,
                        checksum=_file_sha256(file_path),
                    )
                )

        await session.execute(
            update(Video)
            .where(Video.id == video.id)
            .values(
                duration_ms=probe.duration_ms,
                source_fps=probe.source_fps,
                width=probe.width,
                height=probe.height,
                rotation_deg=probe.rotation_deg,
                has_video=probe.has_video,
                has_audio=probe.has_audio,
                perceptual_hash=phash,
                domain=domain,
                status="proxy_ready",
            )
        )

        manifest_hash = ModelManifest.from_settings(settings).manifest_hash()
        chunk_specs = build_chunk_specs(probe.duration_ms)
        for idx, start_ms, end_ms, ov_start, ov_end in chunk_specs:
            chunk = await session.scalar(
                select(Chunk).where(Chunk.video_id == video.id, Chunk.chunk_index == idx)
            )
            if chunk is None:
                chunk = Chunk(
                    video_id=video.id,
                    chunk_index=idx,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    overlap_start_ms=ov_start,
                    overlap_end_ms=ov_end,
                    status="ready",
                )
                session.add(chunk)
                await session.flush()
            await enqueue_stage_run(
                session,
                video_id=video.id,
                chunk_id=chunk.id,
                stage="s1_core_index",
                priority=90,
                manifest_hash=manifest_hash,
            )

        return {
            "duration_ms": probe.duration_ms,
            "is_vfr": probe.is_vfr,
            "chunks": len(chunk_specs),
            "domain": domain,
        }
