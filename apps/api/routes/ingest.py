from __future__ import annotations

import hashlib
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_app_settings, get_db_factory, get_object_store
from packages.core.config import ModelManifest, Settings
from packages.core.db import (
    MediaAsset,
    StageRun,
    Video,
    cancel_video_jobs,
    enqueue_stage_run,
    pause_video_jobs,
    resume_video_jobs,
    session_scope,
)
from packages.core.storage import ObjectStore

router = APIRouter(prefix="/videos", tags=["ingest"])

MEDIA_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".mp3", ".wav", ".flac", ".m4a"}


class ScanRequest(BaseModel):
    directory: str
    recursive: bool = True
    domain: str = "general"


class VideoOut(BaseModel):
    id: uuid.UUID
    title: str
    content_hash: str
    duration_ms: int
    status: str
    domain: str
    has_video: bool
    has_audio: bool
    deduplicated: bool = False


class StageRunOut(BaseModel):
    id: uuid.UUID
    stage: str
    status: str
    attempt: int
    chunk_id: uuid.UUID | None = None
    error_message: str | None = None
    result_json: dict[str, Any] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


async def _register_local_file(
    *,
    src_path: Path,
    title: str,
    domain: str,
    source_path: str | None,
    session: AsyncSession,
    object_store: ObjectStore,
    settings: Settings,
) -> tuple[Video, bool]:
    content_hash = _sha256_file(src_path)
    existing = await session.scalar(select(Video).where(Video.content_hash == content_hash))
    if existing is not None:
        return existing, True

    video_id = uuid.uuid4()
    ext = src_path.suffix.lower() or ".mp4"
    object_key = f"videos/{video_id}/original{ext}"
    await object_store.put_file(object_key, src_path)

    video = Video(
        id=video_id,
        title=title,
        source_path=source_path,
        content_hash=content_hash,
        domain=domain,
        status="uploaded",
    )
    session.add(video)
    await session.flush()

    session.add(
        MediaAsset(
            video_id=video.id,
            asset_type="original",
            object_key=object_key,
            mime_type="video/mp4" if ext == ".mp4" else "application/octet-stream",
            byte_size=src_path.stat().st_size,
            checksum=content_hash,
        )
    )
    manifest_hash = ModelManifest.from_settings(settings).manifest_hash()
    await enqueue_stage_run(
        session,
        video_id=video.id,
        stage="s0_proxy",
        priority=10,
        manifest_hash=manifest_hash,
    )
    return video, False


@router.post("/upload", response_model=VideoOut, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: Annotated[UploadFile, File(...)],
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    title: Annotated[str | None, Form()] = None,
    domain: Annotated[str, Form()] = "general",
) -> VideoOut:
    filename = Path(file.filename or "upload.mp4").name
    ext = Path(filename).suffix.lower() or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)

    try:
        async with session_scope(db_factory) as session:
            video, deduped = await _register_local_file(
                src_path=tmp_path,
                title=title or Path(filename).stem,
                domain=domain,
                source_path=None,
                session=session,
                object_store=object_store,
                settings=settings,
            )
            return VideoOut(
                id=video.id,
                title=video.title,
                content_hash=video.content_hash,
                duration_ms=video.duration_ms,
                status=video.status,
                domain=video.domain,
                has_video=video.has_video,
                has_audio=video.has_audio,
                deduplicated=deduped,
            )
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/scan", response_model=list[VideoOut])
async def scan_directory(
    body: ScanRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> list[VideoOut]:
    root = Path(body.directory)
    if not root.exists() or not root.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory does not exist: {body.directory}")

    pattern = "**/*" if body.recursive else "*"
    files = sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)
    results: list[VideoOut] = []
    async with session_scope(db_factory) as session:
        for path in files:
            video, deduped = await _register_local_file(
                src_path=path,
                title=path.stem,
                domain=body.domain,
                source_path=str(path),
                session=session,
                object_store=object_store,
                settings=settings,
            )
            results.append(
                VideoOut(
                    id=video.id,
                    title=video.title,
                    content_hash=video.content_hash,
                    duration_ms=video.duration_ms,
                    status=video.status,
                    domain=video.domain,
                    has_video=video.has_video,
                    has_audio=video.has_audio,
                    deduplicated=deduped,
                )
            )
    return results


@router.get("", response_model=list[VideoOut])
async def list_videos(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> list[VideoOut]:
    async with session_scope(db_factory) as session:
        videos = (await session.scalars(select(Video).order_by(Video.created_at.desc()))).all()
        return [
            VideoOut(
                id=v.id,
                title=v.title,
                content_hash=v.content_hash,
                duration_ms=v.duration_ms,
                status=v.status,
                domain=v.domain,
                has_video=v.has_video,
                has_audio=v.has_audio,
            )
            for v in videos
        ]


@router.get("/{video_id}", response_model=VideoOut)
async def get_video(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> VideoOut:
    async with session_scope(db_factory) as session:
        video = await session.scalar(select(Video).where(Video.id == video_id))
        if video is None:
            raise HTTPException(status_code=404, detail="Video not found")
        return VideoOut(
            id=video.id,
            title=video.title,
            content_hash=video.content_hash,
            duration_ms=video.duration_ms,
            status=video.status,
            domain=video.domain,
            has_video=video.has_video,
            has_audio=video.has_audio,
        )


@router.get("/{video_id}/jobs", response_model=list[StageRunOut])
async def get_video_jobs(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> list[StageRunOut]:
    async with session_scope(db_factory) as session:
        runs = (
            await session.scalars(
                select(StageRun)
                .where(StageRun.video_id == video_id)
                .order_by(StageRun.created_at.asc())
            )
        ).all()
        return [
            StageRunOut(
                id=r.id,
                stage=r.stage,
                status=r.status,
                attempt=r.attempt,
                chunk_id=r.chunk_id,
                error_message=r.error_message,
                result_json=r.result_json,
            )
            for r in runs
        ]


@router.post("/{video_id}/pause")
async def pause_video(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, int]:
    async with session_scope(db_factory) as session:
        count = await pause_video_jobs(session, video_id)
        return {"paused": count}


@router.post("/{video_id}/resume")
async def resume_video(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, int]:
    async with session_scope(db_factory) as session:
        count = await resume_video_jobs(session, video_id)
        return {"resumed": count}


@router.post("/{video_id}/cancel")
async def cancel_video(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, int]:
    async with session_scope(db_factory) as session:
        count = await cancel_video_jobs(session, video_id)
        return {"cancelled": count}


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(
    video_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> None:
    async with session_scope(db_factory) as session:
        assets = (
            await session.scalars(select(MediaAsset).where(MediaAsset.video_id == video_id))
        ).all()
        keys = [a.object_key for a in assets]
        res = await session.execute(delete(Video).where(Video.id == video_id))
        if (res.rowcount or 0) == 0:
            raise HTTPException(status_code=404, detail="Video not found")
    for key in keys:
        await object_store.delete(key)
