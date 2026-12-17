from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_db_factory, get_object_store
from packages.core.db import MediaAsset, session_scope
from packages.core.storage import LocalObjectStore, ObjectStore

router = APIRouter(prefix="/media", tags=["media"])

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse HTTP Range header into inclusive (start, end) byte bounds."""
    match = _RANGE_RE.match(range_header.strip())
    if not match:
        raise HTTPException(status_code=416, detail="Invalid Range header")
    start_s, end_s = match.groups()
    if not start_s and not end_s:
        raise HTTPException(status_code=416, detail="Empty Range header")

    if not start_s:
        suffix_len = int(end_s)
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1

    if start >= file_size or end < start or end >= file_size:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )
    return start, end


def _stream_file_slice(path: Path, start: int, end: int, chunk_size: int = 256 * 1024):
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            data = fh.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@router.get("/{video_id}/stream")
async def stream_video(
    video_id: uuid.UUID,
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    source: Annotated[str, Query(pattern="^(proxy|original)$")] = "proxy",
) -> Response:
    async with session_scope(db_factory) as session:
        asset = await session.scalar(
            select(MediaAsset).where(
                MediaAsset.video_id == video_id,
                MediaAsset.asset_type == source,
            )
        )
        if asset is None and source == "proxy":
            asset = await session.scalar(
                select(MediaAsset).where(
                    MediaAsset.video_id == video_id,
                    MediaAsset.asset_type == "original",
                )
            )
        if asset is None:
            raise HTTPException(status_code=404, detail="Media asset not found")

    if isinstance(object_store, LocalObjectStore):
        file_path = object_store.resolve_key(asset.object_key)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Media file missing on disk")
        file_size = file_path.stat().st_size
        range_hdr = request.headers.get("range")
        if range_hdr:
            start, end = parse_byte_range(range_hdr, file_size)
            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(end - start + 1),
            }
            return StreamingResponse(
                _stream_file_slice(file_path, start, end),
                status_code=206,
                media_type=asset.mime_type,
                headers=headers,
            )
        return StreamingResponse(
            _stream_file_slice(file_path, 0, file_size - 1),
            status_code=200,
            media_type=asset.mime_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    data = await object_store.get_bytes(asset.object_key)
    return Response(content=data, media_type=asset.mime_type, headers={"Accept-Ranges": "bytes"})


@router.get("/{video_id}/assets/{asset_type}")
async def get_media_asset(
    video_id: uuid.UUID,
    asset_type: str,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> Response:
    async with session_scope(db_factory) as session:
        asset = await session.scalar(
            select(MediaAsset).where(
                MediaAsset.video_id == video_id,
                MediaAsset.asset_type == asset_type,
            )
        )
        if asset is None:
            raise HTTPException(status_code=404, detail=f"Asset {asset_type} not found")
    data = await object_store.get_bytes(asset.object_key)
    return Response(content=data, media_type=asset.mime_type)
