from __future__ import annotations

import asyncio
import io
import re
import tempfile
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import FileResponse

from apps.api.routes.ingest import get_db_session, get_object_store
from packages.core.db.models import Event, Library, Video
from packages.core.ports import ObjectStore
from packages.core.storage.object_store import LocalObjectStore, _sanitize_key

router = APIRouter(tags=["media"])

_SPRITE_SHEET_RE = re.compile(r"^sprites_\d{4}\.jpg$")


class LibrarySummary(BaseModel):
    id: UUID
    name: str
    face_id_enabled: bool


class VideoSummary(BaseModel):
    video_id: UUID
    library_id: UUID
    title: str | None = None
    status: str
    duration_ms: int
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    has_proxy: bool
    has_sprites: bool


async def _get_scoped_video(
    session: AsyncSession,
    library_id: UUID,
    video_id: UUID,
) -> Video:
    video = await session.scalar(
        select(Video).where(Video.id == video_id, Video.library_id == library_id)
    )
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video {video_id} not found in library {library_id}",
        )
    return video


def _validate_allowlisted_key(key: str | None, *, expected_prefix: str) -> str:
    if not key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested media artifact is not available",
        )
    try:
        clean = str(_sanitize_key(key))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invalid media artifact reference",
        ) from exc
    if not clean.startswith(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Media artifact key outside video allowlist",
        )
    return clean


async def _resolve_proxy_local_path(
    request: Request,
    object_store: ObjectStore,
    library_id: UUID,
    video_id: UUID,
    proxy_key: str,
) -> Path:
    if isinstance(object_store, LocalObjectStore):
        try:
            resolved = object_store._resolve(proxy_key)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Invalid proxy artifact key",
            ) from exc
        if not await asyncio.to_thread(resolved.is_file):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Proxy media file not found in object store",
            )
        return resolved

    settings = getattr(request.app.state, "settings", None)
    base_dir = (
        Path(settings.local_storage_path)
        if settings is not None and getattr(settings, "local_storage_path", None)
        else Path(tempfile.gettempdir()) / "ai_media_proxy_cache"
    )
    cache_dir = (base_dir / "_proxy_cache" / str(library_id)).resolve()
    cache_path = (cache_dir / f"{video_id}.mp4").resolve()
    if cache_dir not in cache_path.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid video identifier",
        )

    if await asyncio.to_thread(cache_path.is_file):
        return cache_path

    await asyncio.to_thread(cache_dir.mkdir, parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{video_id}.mp4.tmp")
    get_file = getattr(object_store, "get_file", None)
    try:
        if callable(get_file):
            await get_file(proxy_key, tmp_path)
        else:
            raw = await object_store.get_object(proxy_key)
            await asyncio.to_thread(tmp_path.write_bytes, raw)
    except FileNotFoundError as exc:
        await asyncio.to_thread(tmp_path.unlink, missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Proxy media file not found in object store",
        ) from exc

    await asyncio.to_thread(tmp_path.replace, cache_path)
    return cache_path


def _extract_frame_webp_sync(proxy_path: Path, target_ms: int) -> bytes | None:
    import av
    from PIL import Image

    with av.open(str(proxy_path)) as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        if target_ms > 0 and stream.time_base is not None:
            seek_pts = int((target_ms / 1000.0) / float(stream.time_base))
            container.seek(max(0, seek_pts), stream=stream, backward=True, any_frame=False)

        fps = float(stream.average_rate) if stream.average_rate else 30.0
        best_frame: Any = None
        for idx, frame in enumerate(container.decode(stream)):
            if frame.pts is not None and stream.time_base is not None:
                pts_ms = max(0, round(float(frame.pts * stream.time_base) * 1000))
            else:
                pts_ms = round(idx * 1000.0 / max(1e-3, fps))
            best_frame = frame
            if pts_ms >= target_ms:
                break

        if best_frame is None:
            return None
        rgb = best_frame.to_ndarray(format="rgb24")
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="WEBP", quality=82)
        return buf.getvalue()


@router.get("/libraries", response_model=list[LibrarySummary])
async def list_libraries(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[LibrarySummary]:
    """List available media libraries."""
    rows = list((await session.scalars(select(Library).order_by(Library.created_at.asc()))).all())
    return [
        LibrarySummary(id=lib.id, name=lib.name, face_id_enabled=lib.face_id_enabled)
        for lib in rows
    ]


@router.get("/libraries/{library_id}/videos", response_model=list[VideoSummary])
async def list_library_videos(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[VideoSummary]:
    """List videos scoped to `library_id`."""
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library {library_id} not found",
        )
    rows = list(
        (
            await session.scalars(
                select(Video)
                .where(Video.library_id == library_id)
                .order_by(Video.created_at.desc())
            )
        ).all()
    )
    return [
        VideoSummary(
            video_id=v.id,
            library_id=v.library_id,
            title=v.title,
            status=v.status,
            duration_ms=int(v.duration_ms),
            fps=v.fps,
            width=v.width,
            height=v.height,
            has_proxy=bool(v.proxy_key),
            has_sprites=bool(v.sprites_key),
        )
        for v in rows
    ]


@router.api_route(
    "/libraries/{library_id}/videos/{video_id}/proxy",
    methods=["GET", "HEAD"],
)
async def stream_video_proxy(
    library_id: UUID,
    video_id: UUID,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> FileResponse:
    """Stream proxy.mp4 strictly by video_id scoped to library_id using Starlette Range FileResponse."""
    video = await _get_scoped_video(session, library_id, video_id)
    proxy_key = _validate_allowlisted_key(
        video.proxy_key, expected_prefix=f"videos/{video_id}/"
    )
    local_path = await _resolve_proxy_local_path(
        request, object_store, library_id, video_id, proxy_key
    )
    return FileResponse(
        path=local_path,
        media_type="video/mp4",
        content_disposition_type="inline",
    )


@router.get("/libraries/{library_id}/videos/{video_id}/events/{event_id}/keyframe")
async def get_event_keyframe(
    library_id: UUID,
    video_id: UUID,
    event_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    idx: Annotated[int, Query(ge=0, le=32)] = 0,
) -> Response:
    """Serve an allowlisted event keyframe WebP image by (library_id, video_id, event_id)."""
    video = await _get_scoped_video(session, library_id, video_id)
    event = await session.scalar(
        select(Event).where(Event.id == event_id, Event.video_id == video.id)
    )
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event {event_id} not found for video {video_id}",
        )
    kf_keys = list(event.keyframe_keys or [])
    if idx >= len(kf_keys):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Keyframe index {idx} not available for event {event_id}",
        )
    kf_key = _validate_allowlisted_key(
        kf_keys[idx], expected_prefix=f"videos/{video_id}/"
    )
    try:
        data = await object_store.get_object(kf_key)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Keyframe WebP not found in object store",
        ) from exc
    return Response(
        content=data,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/libraries/{library_id}/videos/{video_id}/thumbnail")
async def get_timestamp_thumbnail(
    library_id: UUID,
    video_id: UUID,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    t_ms: Annotated[int, Query(ge=0)] = 0,
) -> Response:
    """Serve the best-frame WebP thumbnail near `t_ms` (from event keyframe or proxy frame)."""
    video = await _get_scoped_video(session, library_id, video_id)
    nearest_event = await session.scalar(
        select(Event)
        .where(Event.video_id == video.id, Event.is_idle.is_(False))
        .order_by(
            func.abs(((func.lower(Event.span) + func.upper(Event.span)) / 2) - t_ms).asc()
        )
        .limit(1)
    )
    if nearest_event is not None and nearest_event.keyframe_keys:
        kf_key = _validate_allowlisted_key(
            nearest_event.keyframe_keys[0], expected_prefix=f"videos/{video_id}/"
        )
        try:
            data = await object_store.get_object(kf_key)
            return Response(
                content=data,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=3600"},
            )
        except FileNotFoundError:
            pass

    proxy_key = _validate_allowlisted_key(
        video.proxy_key, expected_prefix=f"videos/{video_id}/"
    )
    local_path = await _resolve_proxy_local_path(
        request, object_store, library_id, video_id, proxy_key
    )
    webp = await asyncio.to_thread(_extract_frame_webp_sync, local_path, t_ms)
    if webp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Could not extract thumbnail frame",
        )
    return Response(
        content=webp,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/libraries/{library_id}/videos/{video_id}/sprites.vtt")
async def get_sprites_vtt(
    library_id: UUID,
    video_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> Response:
    """Serve the allowlisted WebVTT sprite coordinate map for hover previews."""
    video = await _get_scoped_video(session, library_id, video_id)
    vtt_key = _validate_allowlisted_key(
        video.sprites_key, expected_prefix=f"videos/{video_id}/"
    )
    try:
        data = await object_store.get_object(vtt_key)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sprites VTT not found in object store",
        ) from exc
    return Response(
        content=data,
        media_type="text/vtt; charset=utf-8",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/libraries/{library_id}/videos/{video_id}/sprites/{sheet_name}")
async def get_sprite_sheet(
    library_id: UUID,
    video_id: UUID,
    sheet_name: str,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> Response:
    """Serve an allowlisted 10x10 JPEG sprite sheet by strict regex filename."""
    if not _SPRITE_SHEET_RE.fullmatch(sheet_name):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invalid sprite sheet name",
        )
    video = await _get_scoped_video(session, library_id, video_id)
    if video.sprites_key:
        base = video.sprites_key.rsplit("/", 1)[0]
        sheet_key = f"{base}/{sheet_name}"
    else:
        sheet_key = f"videos/{video_id}/sprites/{sheet_name}"
    sheet_key = _validate_allowlisted_key(
        sheet_key, expected_prefix=f"videos/{video_id}/"
    )
    try:
        data = await object_store.get_object(sheet_key)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sprite sheet not found in object store",
        ) from exc
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


__all__ = [
    "LibrarySummary",
    "VideoSummary",
    "get_event_keyframe",
    "get_sprite_sheet",
    "get_sprites_vtt",
    "get_timestamp_thumbnail",
    "list_libraries",
    "list_library_videos",
    "router",
    "stream_video_proxy",
]
