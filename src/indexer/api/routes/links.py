"""Import a hosted recording into the same restricted intake as a local upload."""

import asyncio
import hashlib
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID, uuid4, uuid5

from fastapi import Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from indexer.api.deps import current, library, require, scope, within
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.media import hosted
from indexer.media.hosted_subtitles import MAX_SUBTITLE_BYTES, Captions, SubtitleSource
from indexer.media.probe import probe
from indexer.storage.base import new_key
from indexer.storage.local import Local

from .uploads import register_media

_downloading = asyncio.Lock()
_authorize = require("import")


def link_import_enabled():
    return (
        settings.profile == "fixture"
        and settings.auth_mode == "local"
        and settings.object_backend == "local"
    )


class VideoLink(BaseModel, extra="forbid"):
    url: str = Field(min_length=1, max_length=4096, repr=False)
    language: str = Field(default="und", min_length=1, max_length=30)
    subtitle: str | None = Field(
        default=None, min_length=1, max_length=MAX_SUBTITLE_BYTES, repr=False
    )


class ImportedVideo(BaseModel):
    video_id: UUID
    title: str
    size_bytes: str
    state: Literal["restricted"] = "restricted"
    subtitle_source: SubtitleSource | None = None
    subtitle_language: str | None = None


SUBTITLE_NAMES: dict[SubtitleSource, str] = {
    "host": "host.srt",
    "automatic": "automatic.srt",
    "uploaded": "subtitles.srt",
}


async def replay(db, user, uid, video):
    row = (
        await db.execute(
            select(t.uploads.c.name_display, t.uploads.c.size, t.revisions.c.video_id)
            .join(t.revisions, t.uploads.c.revision_id == t.revisions.c.id)
            .where(
                within(t.uploads, user),
                t.uploads.c.id == uid,
                t.uploads.c.principal_id == user["principal_id"],
            )
        )
    ).one_or_none()
    if row:
        if row.video_id != video:
            raise HTTPException(409)
        side = (
            await db.execute(
                select(t.uploads.c.name_display, t.uploads.c.language).where(
                    within(t.uploads, user),
                    t.uploads.c.binding == uid,
                    t.uploads.c.kind.in_(("subtitle", "alternate_subtitle")),
                    t.uploads.c.principal_id == user["principal_id"],
                )
            )
        ).one_or_none()
        return ImportedVideo(
            video_id=video,
            title=row.name_display,
            size_bytes=str(row.size),
            subtitle_source=next(
                (k for k, v in SUBTITLE_NAMES.items() if side and v == side.name_display), None
            ),
            subtitle_language=side.language if side else None,
        )


def inspect_video(path):
    if path.stat().st_size > hosted.MAX_BYTES:
        raise hosted.TooLarge
    info = probe(path)
    if info["duration_ms"] > 86400000 or not any(
        s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        for s in info["streams"]
    ):
        raise ValueError("Expected a short recording")
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest(), info["duration_ms"]


async def record(db, user, uid, video, files, created):
    backend = Local(settings.media_root)
    revision = None
    for kind, path, checksum, title, language in files:
        key = new_key("source")
        target = backend.path(key)
        target.parent.mkdir(exist_ok=True, parents=True)
        path.rename(target)
        created.append(target)
        size, version = backend.stat(key)
        if kind == "media":
            _, revision = await register_media(
                db, user, title, size, key, version, checksum, video_id=video
            )
        await db.execute(
            t.uploads.insert().values(
                **scope(user),
                id=uid if kind == "media" else uuid4(),
                principal_id=user["principal_id"],
                name_display=title,
                size=size,
                part_size=min(4 * 1024**2, settings.max_inflight_bytes),
                kind=kind,
                binding=None if kind == "media" else uid,
                language=language,
                state="complete",
                expected_digest=checksum,
                object_ref=key,
                revision_id=revision,
                expires_at=datetime.now(UTC) + timedelta(days=1),
            )
        )


@library.post("/uploads/link", status_code=201)
async def import_link(
    library_id: UUID,
    request: Request,
    body: VideoLink,
    idempotency_key: str = Header(min_length=1, max_length=128),
) -> ImportedVideo:
    if not link_import_enabled():
        raise HTTPException(404)
    # Do not hold a connection or library lock during network I/O. Recheck
    # the session, CSRF, membership and epoch before admitting the recording.
    async with engine.begin() as db:
        user = await _authorize(library_id, db, await current(request, db))
        uid = uuid5(
            library_id, f"link/{user['tenant_id']}/{user['principal_id']}/{idempotency_key}"
        )
        video = uuid5(uid, hashlib.sha256(body.model_dump_json().encode()).hexdigest())
        if prior := await replay(db, user, uid, video):
            return prior
    try:
        hosted.validate_url(body.url)
    except ValueError:
        raise HTTPException(422, "Use a public HTTP or HTTPS video link") from None
    subtitle = (
        Captions("uploaded", body.language, body.subtitle.encode()) if body.subtitle else None
    )
    if subtitle and len(subtitle.data) > MAX_SUBTITLE_BYTES:
        raise HTTPException(413)
    if _downloading.locked():
        raise HTTPException(429)
    async with _downloading:
        settings.media_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=settings.media_root) as scratch:
            folder = Path(scratch)
            try:
                path, title = await hosted.download(
                    body.url,
                    folder,
                    request.is_disconnected,
                    language=None if subtitle else body.language,
                )
                checksum, duration = await asyncio.to_thread(inspect_video, path)
                if subtitle is None:
                    subtitle = await asyncio.to_thread(hosted.read_captions, folder, duration)
            except hosted.TooLarge:
                raise HTTPException(413) from None
            except (TimeoutError, subprocess.TimeoutExpired):
                raise HTTPException(504) from None
            except (ValueError, subprocess.CalledProcessError):
                raise HTTPException(422, "No supported recording found") from None
            except OSError:
                raise HTTPException(503) from None
            files = [("media", path, checksum, title, body.language)]
            if subtitle:
                side = folder / "subtitles.srt"
                await asyncio.to_thread(side.write_bytes, subtitle.data)
                files.append(
                    (
                        "subtitle" if subtitle.matches else "alternate_subtitle",
                        side,
                        hashlib.sha256(subtitle.data).hexdigest(),
                        SUBTITLE_NAMES[subtitle.source],
                        subtitle.language,
                    )
                )
            if await request.is_disconnected():
                raise HTTPException(499)
            result = ImportedVideo(
                video_id=video,
                title=title,
                size_bytes=str(path.stat().st_size),
                subtitle_source=subtitle.source if subtitle else None,
                subtitle_language=subtitle.language if subtitle else None,
            )
            created: list[Path] = []
            try:
                async with engine.begin() as db:
                    fresh = await _authorize(library_id, db, await current(request, db))
                    if fresh != user:
                        raise HTTPException(403)
                    if prior := await replay(db, user, uid, video):
                        return prior
                    await record(db, user, uid, video, files, created)
            except BaseException:
                for target in created:
                    target.unlink(missing_ok=True)
                raise
            return result
