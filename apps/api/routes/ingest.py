from __future__ import annotations

import hashlib
import tempfile
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import ChunkState, Library, Video
from packages.core.db.repos.chunk_repo import ChunkSpec, enqueue_chunks
from packages.core.db.session import create_engine, create_session_factory
from packages.core.ports import ObjectStore
from packages.core.storage import create_object_store

router = APIRouter(tags=["ingest"])

PRIORITY_UPLOAD = 10
PRIORITY_BACKFILL = 0


class IngestVideoResponse(BaseModel):
    video_id: UUID
    job_status: str


class VideoStatusResponse(BaseModel):
    video_id: UUID
    library_id: UUID
    status: str
    duration_ms: int
    proxy_key: str | None = None
    wav_key: str | None = None
    sprites_key: str | None = None


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession from app.state, lazily initializing engine if needed."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        settings = request.app.state.settings
        engine = create_engine(settings.postgres_dsn)
        session_factory = create_session_factory(engine)
        request.app.state.engine = engine
        request.app.state.session_factory = session_factory

    async with session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


def get_object_store(request: Request) -> ObjectStore:
    """Return the configured ObjectStore from app.state."""
    store: ObjectStore | None = getattr(request.app.state, "object_store", None)
    if store is None:
        store = create_object_store(request.app.state.settings)
        request.app.state.object_store = store
    return store


async def _stream_upload_to_store(
    upload: UploadFile,
    object_store: ObjectStore,
    key: str,
) -> str:
    content_type = upload.content_type or "application/octet-stream"
    digest = hashlib.sha256()

    put_file = getattr(object_store, "put_file", None)
    if callable(put_file):
        with tempfile.NamedTemporaryFile(suffix=Path(key).suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await upload.read(1024 * 1024):
                digest.update(chunk)
                tmp.write(chunk)
        try:
            await put_file(key, tmp_path, content_type=content_type)
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        data = await upload.read()
        digest.update(data)
        await object_store.put_object(key, data, content_type=content_type)

    return digest.hexdigest()


@router.post(
    "/libraries/{library_id}/videos",
    response_model=IngestVideoResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def ingest_video(
    library_id: UUID,
    file: Annotated[UploadFile, File(...)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    title: Annotated[str | None, Form()] = None,
    priority: Annotated[int | None, Form()] = None,
    job_kind: Annotated[Literal["upload", "backfill"], Form()] = "upload",
) -> IngestVideoResponse:
    """Upload a video to ObjectStore, insert a videos row, and enqueue s0_proxy."""
    library = await session.get(Library, library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library {library_id} not found",
        )

    video_id = uuid.uuid4()
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    source_key = f"videos/{video_id}/source{ext}"
    content_hash = await _stream_upload_to_store(file, object_store, source_key)

    existing = await session.scalar(
        select(Video).where(
            Video.library_id == library_id,
            Video.content_hash == content_hash,
        )
    )
    if existing is not None:
        delete_fn = getattr(object_store, "delete_object", None)
        if callable(delete_fn):
            await delete_fn(source_key)
        latest_chunk = await session.scalar(
            select(ChunkState)
            .where(ChunkState.video_id == existing.id, ChunkState.stage == "s0_proxy")
            .limit(1)
        )
        return IngestVideoResponse(
            video_id=existing.id,
            job_status=latest_chunk.status if latest_chunk is not None else existing.status,
        )

    video = Video(
        id=video_id,
        library_id=library_id,
        title=title or file.filename,
        source_uri=source_key,
        content_hash=content_hash,
        duration_ms=0,
        status="queued",
    )
    session.add(video)
    await session.flush()

    resolved_priority = (
        priority
        if priority is not None
        else (PRIORITY_UPLOAD if job_kind == "upload" else PRIORITY_BACKFILL)
    )
    await enqueue_chunks(
        session,
        video.id,
        [ChunkSpec(chunk_idx=0, stage="s0_proxy", stage_version="1", priority=resolved_priority)],
    )
    await session.commit()

    return IngestVideoResponse(video_id=video.id, job_status="pending")


@router.get(
    "/libraries/{library_id}/videos/{video_id}",
    response_model=VideoStatusResponse,
)
async def get_video_status(
    library_id: UUID,
    video_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> VideoStatusResponse:
    """Return current video metadata and Stage 0 artifact keys."""
    video = await session.scalar(
        select(Video).where(Video.id == video_id, Video.library_id == library_id)
    )
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video {video_id} not found in library {library_id}",
        )
    return VideoStatusResponse(
        video_id=video.id,
        library_id=video.library_id,
        status=video.status,
        duration_ms=video.duration_ms,
        proxy_key=video.proxy_key,
        wav_key=video.wav_key,
        sprites_key=video.sprites_key,
    )


__all__ = [
    "IngestVideoResponse",
    "VideoStatusResponse",
    "get_db_session",
    "get_object_store",
    "ingest_video",
    "router",
]
