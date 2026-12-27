import asyncio
import hashlib
import io
import json
import logging
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal
from uuid import UUID, uuid4, uuid5

from fastapi import BackgroundTasks, Depends, Header, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from indexer.api.deps import latest_revision, library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.media.hosted_subtitles import MAX_SUBTITLE_BYTES
from indexer.media.intake import inspect_upload
from indexer.media.probe import probe
from indexer.media.subtitles import parse
from indexer.policy import tracks
from indexer.policy.decide import decide
from indexer.providers.local import enabled, speech_enabled
from indexer.search.coverage import coverage
from indexer.storage import discard, store
from indexer.storage.base import new_key
from indexer.storage.local import Local
from indexer.telemetry import emit, tracked
from indexer.worker.scheduler import digest as fingerprint
from indexer.worker.scheduler import enqueue


class Upload(BaseModel):
    display_name: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(gt=0, le=2**40)
    media_kind: Literal["media", "subtitle"]
    source_binding: UUID | None = None
    profile: Literal["fixture"] = "fixture"
    language: str = Field(default="und", max_length=30)


class Complete(BaseModel):
    digests: list[str]
    sidecar_ids: list[UUID] = Field(default_factory=list, max_length=1)


class Review(BaseModel):
    decision: Literal["reviewed_synthetic_nonpersonal", "reviewed_local_nonpersonal"]
    expected_revision: int
    analyses: tuple[tracks.Kind, ...] = Field(default=(), max_length=len(tracks.METHODS))
    adapt_to_streams: bool = Field(default=False, strict=True)
    use_whisper: bool | None = Field(default=None, strict=True)


def approved_analyses(body: Review, streams: set[str]):
    requested = body.analyses
    if requested and body.decision != "reviewed_local_nonpersonal":
        raise HTTPException(403)
    if len(set(requested)) != len(requested):
        raise HTTPException(422)
    if body.adapt_to_streams:
        requested = tuple(k for k in requested if tracks.STREAMS[k] in streams)
    for kind in requested:
        if tracks.STREAMS[kind] not in streams:
            raise HTTPException(422, "Selected analysis requires a missing media stream")
        if not tracks.installed(kind):
            raise HTTPException(503, "Selected local provider unavailable")
    return requested


u = t.uploads.c
p = t.parts.c
upload_user = Depends(require("import"))


async def upload_write(db=Depends(transaction)):
    # Reuse the transaction holding the authorization and upload locks.
    # The next part or job poll can arrive as soon as the client sees success.
    yield db
    await db.commit()


write_db = Depends(upload_write, scope="function")


async def owned(db, user, uid):
    row = (
        (
            await db.execute(
                select(t.uploads)
                .where(
                    within(t.uploads, user),
                    u.id == uid,
                    u.principal_id == user["principal_id"],
                    u.expires_at > func.now(),
                )
                .with_for_update()
            )
        )
        .mappings()
        .first()
    )
    if not row:
        raise HTTPException(404)
    return row


async def received(db, row):
    return (
        (
            await db.execute(
                select(t.parts)
                .where(within(t.parts, row), p.upload_id == row.id)
                .order_by(p.ordinal)
            )
        )
        .mappings()
        .all()
    )


def status(row, parts):
    return {
        "id": row.id,
        "part_bytes": row.part_size,
        "received_parts": {str(part.ordinal): part.digest for part in parts},
        "state": row.state,
        "expires_at": row.expires_at,
        "size_bytes": str(row.size),
        "language": row.language,
    }


@library.post("/uploads", status_code=201)
async def start(
    body: Upload,
    idempotency_key: str | None = Header(default=None, min_length=1, max_length=128),
    user=upload_user,
    db=write_db,
):
    if settings.profile != "fixture":
        raise HTTPException(503)
    if body.media_kind == "subtitle":
        if not body.source_binding or body.size_bytes > 4 * 1024**2:
            raise HTTPException(422)
        parent = await owned(db, user, body.source_binding)
        if parent.kind != "media" or parent.state != "open":
            raise HTTPException(409)
    elif body.source_binding:
        raise HTTPException(422)
    # Replaying a lost response must resolve to the same transfer, including
    # when two attempts reach different API processes concurrently.
    uid = (
        uuid5(
            user["library_id"],
            f"upload/{user['tenant_id']}/{user['principal_id']}/{idempotency_key}",
        )
        if idempotency_key is not None
        else uuid4()
    )
    metadata = {
        "name_display": body.display_name,
        "size": body.size_bytes,
        "kind": body.media_kind,
        "binding": body.source_binding,
        "language": body.language,
    }
    created = await db.execute(
        insert(t.uploads)
        .values(
            **scope(user),
            **metadata,
            id=uid,
            principal_id=user["principal_id"],
            part_size=min(4 * 1024**2, settings.max_inflight_bytes),
            state="open",
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        .on_conflict_do_nothing(index_elements=[u.id])
        .returning(t.uploads)
    )
    row = created.mappings().first()
    if not row:
        row = await owned(db, user, uid)
        if row.state == "cancelled" or any(row[key] != value for key, value in metadata.items()):
            raise HTTPException(409)
        return status(row, await received(db, row))
    emit("upload.started", bytes_received=row.size)
    return status(row, [])


@library.get("/uploads/{uid}")
async def inspect(uid: UUID, user=upload_user, db=Depends(transaction)):
    row = await owned(db, user, uid)
    return status(row, await received(db, row))


@library.delete("/uploads/{uid}", status_code=204)
async def abandon(uid: UUID, background: BackgroundTasks, user=upload_user, db=write_db):
    row = await owned(db, user, uid)
    if row.state == "complete":
        raise HTTPException(409)
    if task := await discard.discard_transfer(db, row):
        background.add_task(discard.drain, task)


@library.put("/uploads/{uid}/parts/{ordinal}")
async def put(
    uid: UUID,
    ordinal: int,
    request: Request,
    content_range: str = Header(),
    digest: str = Header(),
    user=upload_user,
    db=write_db,
):
    row = await owned(db, user, uid)
    offset = ordinal * row.part_size
    length = min(row.part_size, row.size - offset)
    if (
        row.state != "open"
        or ordinal < 0
        or length <= 0
        or content_range != f"bytes {offset}-{offset + length - 1}/{row.size}"
    ):
        raise HTTPException(409)
    data = bytearray()
    async for piece in request.stream():
        if len(data) + len(piece) > length:
            raise HTTPException(413)
        data.extend(piece)
    if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
        raise HTTPException(422)
    earlier = await db.scalar(select(p.digest).where(p.upload_id == uid, p.ordinal == ordinal))
    if earlier and earlier != digest:
        raise HTTPException(409)
    if not earlier:
        backend = store()
        key = new_key()
        await discard.write_reserved(
            db, user, [key], lambda: backend.put_staged(io.BytesIO(data), key=key)
        )
        size, version = await asyncio.to_thread(backend.stat, key)
        if size != length:
            raise HTTPException(503)
        await db.execute(
            t.parts.insert().values(
                **scope(user),
                upload_id=uid,
                ordinal=ordinal,
                size=length,
                digest=digest,
                object_ref=key,
                version=version,
            )
        )
    emit("upload.chunk", logging.DEBUG, bytes_received=length)
    return {"ordinal": ordinal, "received_bytes": str(length), "digest": digest}


@tracked
def assemble(parts, size, stage, target):
    backend = store()
    checksum = hashlib.sha256()

    def concatenate(output):
        for part in parts:
            chunk = backend.read_range(part.object_ref, 0, part.size, part.version)
            if hashlib.sha256(chunk).hexdigest() != part.digest:
                raise ValueError("Part changed")
            output.write(chunk)
            checksum.update(chunk)
        if output.tell() != size:
            raise ValueError("Missing data")

    if isinstance(backend, Local):
        with backend.stage_writer(stage) as output:
            concatenate(output)
    else:
        with TemporaryFile() as output:
            concatenate(output)
            output.seek(0)
            stage = backend.put_staged(output, key=stage)
    key = backend.promote(stage, "source", target=target)
    actual, version = backend.stat(key)
    if actual != size:
        raise ValueError("Size mismatch")
    return key, version, checksum.hexdigest()


async def register_media(db, user, title, size, key, version, checksum, *, video_id=None):
    video = await db.scalar(
        t.sources.insert()
        .values(**scope(user), id=video_id or uuid4(), title=title, kind="file", state="restricted")
        .returning(t.sources.c.id)
    )
    revision = await db.scalar(
        t.revisions.insert()
        .values(
            **scope(user),
            video_id=video,
            version=1,
            object_ref=key,
            object_version=version,
            size=size,
            content_digest=checksum,
        )
        .returning(t.revisions.c.id)
    )
    return video, revision


@library.post("/uploads/{uid}/complete")
async def complete(
    uid: UUID,
    body: Complete,
    background: BackgroundTasks,
    idempotency_key: str = Header(min_length=1),
    user=upload_user,
    db=write_db,
):
    row = await owned(db, user, uid)
    parts = await received(db, row)
    if (
        row.state == "cancelled"
        or [part.digest for part in parts] != body.digests
        or sum(part.size for part in parts) != row.size
    ):
        raise HTTPException(409)
    if row.kind == "subtitle" and body.sidecar_ids:
        raise HTTPException(409)
    if row.state == "complete":
        if row.kind == "subtitle":
            # Linking the parent later must not change the original acknowledgement.
            return {"id": uid, "video_id": None, "state": "complete", "revision_id": None}
        attached = await db.scalars(
            select(u.id).where(
                within(t.uploads, user),
                u.binding == uid,
                u.kind == "subtitle",
                u.revision_id == row.revision_id,
            )
        )
        if list(attached) != body.sidecar_ids:
            raise HTTPException(409)
        video = await db.scalar(
            select(t.revisions.c.video_id).where(
                within(t.revisions, user), t.revisions.c.id == row.revision_id
            )
        )
        return {
            "id": uid,
            "video_id": video,
            "state": "restricted",
            "revision_id": row.revision_id,
        }
    for side_id in body.sidecar_ids:
        side = await owned(db, user, side_id)
        if (
            side.binding != uid
            or side.state != "complete"
            or side.kind != "subtitle"
            or side.revision_id
        ):
            raise HTTPException(409)
    stage, target = new_key(), new_key("source")
    key, version, checksum = await discard.write_reserved(
        db, user, [stage, target], assemble, parts, row.size, stage, target
    )
    video = revision = None
    if row.kind == "media":
        video, revision = await register_media(
            db, user, row.name_display, row.size, key, version, checksum
        )
        await db.execute(
            t.uploads.update().where(u.id.in_(body.sidecar_ids)).values(revision_id=revision)
        )
    await db.execute(
        t.uploads.update()
        .where(u.id == uid)
        .values(state="complete", expected_digest=checksum, object_ref=key, revision_id=revision)
    )
    if task := await discard.discard_transfer(db, row, completed=True):
        background.add_task(discard.drain, task)
    emit("upload.assembled", bytes_received=row.size)
    return {
        "id": uid,
        "state": "restricted" if video else "complete",
        "video_id": video,
        "revision_id": revision,
    }


@library.post("/videos/{video_id}/review", status_code=202)
async def review(
    video_id: UUID,
    body: Review,
    idempotency_key: str = Header(min_length=1),
    user=Depends(require("review")),
    db=write_db,
):
    if settings.profile != "fixture":
        raise HTTPException(403)
    source = (
        await db.execute(
            select(t.sources)
            .where(within(t.sources, user), t.sources.c.id == video_id)
            .with_for_update()
        )
    ).first()
    if not source:
        raise HTTPException(404)
    rev = (
        await db.execute(
            select(t.revisions).where(latest_revision(user), t.revisions.c.video_id == video_id)
        )
    ).one()
    a = t.approvals.c
    key = fingerprint(idempotency_key)
    signature = fingerprint(body.model_dump())
    prior = (
        await db.execute(
            select(t.approvals).where(
                within(t.approvals, user),
                a.revision_id == rev.id,
                a.principal_id == user["principal_id"],
                a.key_digest == key,
            )
        )
    ).first()
    if prior:
        if prior.epoch != user["epoch"] or prior.body_digest != signature:
            raise HTTPException(409)
        return prior.result
    if source.review_version != body.expected_revision:
        raise HTTPException(412)
    if source.state != "restricted":
        raise HTTPException(409)
    attached = (
        await db.execute(
            select(u.id, u.kind, u.expected_digest).where(
                within(t.uploads, user),
                u.revision_id == rev.id,
                u.kind.in_(("subtitle", "alternate_subtitle")),
            )
        )
    ).one_or_none()
    side = attached.expected_digest if attached else None
    streams: set[str] = set()
    if body.decision == "reviewed_local_nonpersonal":
        if settings.auth_mode != "local" or not await db.scalar(
            select(u.id).where(
                within(t.uploads, user),
                u.revision_id == rev.id,
                u.kind == "media",
                u.principal_id == user["principal_id"],
            )
        ):
            raise HTTPException(403)
        try:
            info = await asyncio.to_thread(inspect_upload, rev)
        except (ValueError, OSError, subprocess.TimeoutExpired):
            raise HTTPException(422, "Unsupported or damaged recording") from None
        duration = info["duration_ms"]
        streams = {s["codec_type"] for s in info["streams"]}
        audio = "audio" in streams
        if body.use_whisper is True and not audio:
            raise HTTPException(422, "No audio track to transcribe")
        if body.use_whisper is False and not attached:
            raise HTTPException(422, "No captions attached")
        if attached:
            # Keep the source file in either case. Only an active subtitle
            # is consumed by the worker instead of speech recognition.
            use_speech = (
                body.use_whisper
                if body.use_whisper is not None
                else (audio and attached.kind == "alternate_subtitle")
            )
            kind = "alternate_subtitle" if use_speech else "subtitle"
            if use_speech:
                side = None
            if kind != attached.kind:
                await db.execute(
                    t.uploads.update()
                    .where(within(t.uploads, user), u.id == attached.id, u.revision_id == rev.id)
                    .values(kind=kind)
                )
        if not side and audio and not speech_enabled():
            raise HTTPException(503, "Attach an SRT or install local speech recognition")
    else:
        if body.use_whisper is not None:
            raise HTTPException(422)
        # The synthetic test path still verifies both server-owned digests.
        manifest = json.loads(Path(".local/fixtures/manifest.json").read_text())
        if rev.content_digest != manifest[".mp4"] or side != manifest[".srt"]:
            raise HTTPException(403)
        duration = 14000
        audio = False
    await db.execute(
        t.sources.update()
        .where(t.sources.c.id == video_id)
        .values(state="reviewed", review_version=source.review_version + 1)
    )
    await db.execute(
        t.revisions.update().where(t.revisions.c.id == rev.id).values(duration_ms=duration)
    )
    for purpose in ("process", "search", "playback"):
        await db.execute(
            t.reviews.insert().values(
                **scope(user),
                revision_id=rev.id,
                start_ms=0,
                end_ms=duration,
                modality="all",
                decision="nonpersonal",
                reviewer=user["principal_id"],
                purpose=purpose,
                epoch=user["epoch"],
            )
        )
    analyses = approved_analyses(body, streams)
    if analyses and not await tracks.permitted(db, user, rev.id):
        raise HTTPException(403)
    for kind in analyses:
        await tracks.approve_track(db, user, rev.id, duration, kind)
    stage = "subtitle" if side else "transcribe" if audio else "playback"
    job = await enqueue(db, user, user["epoch"], stage, rev.content_digest + (side or ""), rev.id)
    emit("upload.approved", stage=stage, job_id=job, channels=len(analyses))
    result = {
        "video_id": video_id,
        "job_id": job,
        "state": "ready",
        "analyses": analyses,
        "missing_stream": [kind for kind in body.analyses if kind not in analyses],
    }
    await db.execute(
        t.approvals.insert().values(
            **scope(user),
            revision_id=rev.id,
            principal_id=user["principal_id"],
            epoch=user["epoch"],
            key_digest=key,
            body_digest=signature,
            result=jsonable_encoder(result),
        )
    )
    return result


def byte_range(value, size):
    if not value:
        return 0, size
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", value)
    if match and any(match.groups()) and len(value) < 60:
        left, right = match.groups()
        start = int(left) if left else max(0, size - int(right))
        end = min(size, int(right) + 1) if left and right else size
        if 0 <= start < end <= size:
            return start, end
    raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})


@library.get("/media/{asset}")
async def media(
    asset: UUID, request: Request, user=Depends(require("read")), db=Depends(transaction)
):
    row = (
        await db.execute(
            select(t.renditions)
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(within(t.renditions, user), t.renditions.c.id == asset, latest_revision(user))
        )
    ).first()
    if not row or not await decide(db, user, row.revision_id, "playback", None, user["epoch"]):
        raise HTTPException(404)
    raw = request.headers.get("range")
    start, end = byte_range(raw, row.size)
    if raw:
        end = min(end, start + min(8 * 1024**2, settings.max_inflight_bytes))
    if end - start > settings.max_inflight_bytes:
        raise HTTPException(413)
    data = await asyncio.to_thread(store().read_range, row.object_ref, start, end, row.version)
    headers = {"Accept-Ranges": "bytes"}
    if raw:
        headers["Content-Range"] = f"bytes {start}-{end - 1}/{row.size}"
    return Response(data, status_code=206 if raw else 200, headers=headers, media_type=row.mime)


class SourceCue(BaseModel):
    id: str
    start_ms: int
    end_ms: int
    text: str
    language: str


class SourceCaptions(BaseModel):
    preview: bool
    language: str
    prefer_whisper: bool
    has_audio: bool
    items: list[SourceCue]


def read_source_cues(row, preview):
    backend = store()
    if not 0 < row.size <= MAX_SUBTITLE_BYTES:
        raise ValueError("Invalid subtitle size")
    data = backend.read_range(row.object_ref, 0, row.size, backend.stat(row.object_ref)[1])
    if hashlib.sha256(data).hexdigest() != row.expected_digest:
        raise ValueError("Changed subtitle")
    result = []
    for i, (start, end, text) in enumerate(parse(data.decode("utf-8-sig"))):
        if preview and i >= 8:
            break
        result.append(
            SourceCue(
                id=f"source-{i}",
                start_ms=start,
                end_ms=end,
                text=text[:350] if preview else text,
                language=row.language,
            )
        )
    return result


@library.get("/videos/{video_id}/source-captions")
async def source_captions(
    video_id: UUID, user=Depends(require("review")), db=Depends(transaction)
) -> SourceCaptions:
    """Only the uploader can preview a restricted SRT or compare it with published speech."""
    if (
        settings.auth_mode != "local"
        or settings.object_backend != "local"
        or settings.profile != "fixture"
    ):
        raise HTTPException(404)
    rev, source = t.revisions.c, t.sources.c
    row = (
        await db.execute(
            select(
                t.uploads,
                source.state.label("source_state"),
                source.review_version,
                rev.object_ref.label("video_ref"),
            )
            .join(t.revisions, rev.id == u.revision_id)
            .join(t.sources, source.id == rev.video_id)
            .where(
                within(t.uploads, user),
                within(t.sources, user),
                latest_revision(user),
                source.id == video_id,
                u.principal_id == user["principal_id"],
                u.state == "complete",
                u.kind.in_(("subtitle", "alternate_subtitle")),
            )
        )
    ).one_or_none()
    if not row:
        raise HTTPException(404)
    preview = row.source_state == "restricted" and row.review_version == 0
    if not preview and (
        row.source_state != "published"
        or row.kind != "alternate_subtitle"
        or not await decide(db, user, row.revision_id, "playback", None, user["epoch"])
        or not await decide(db, user, row.revision_id, "search", None, user["epoch"])
    ):
        raise HTTPException(404)
    try:
        items = await asyncio.to_thread(read_source_cues, row, preview)
        audio = True
        if preview:
            info = await asyncio.to_thread(probe, Local(settings.media_root).path(row.video_ref))
            audio = any(stream["codec_type"] == "audio" for stream in info["streams"])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise HTTPException(422, "Caption track unavailable") from None
    return SourceCaptions(
        preview=preview,
        language=row.language,
        prefer_whisper=row.kind == "alternate_subtitle",
        has_audio=audio,
        items=items,
    )


@library.get("/videos/{video_id}/playback")
async def playback(video_id: UUID, user=Depends(require("read")), db=Depends(transaction)):
    row = (
        await db.execute(
            select(
                t.renditions.c.id,
                t.renditions.c.mime,
                t.revisions.c.id.label("revision"),
                t.revisions.c.duration_ms,
            )
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(latest_revision(user), t.revisions.c.video_id == video_id)
        )
    ).first()
    if not row or not await decide(db, user, row.revision, "playback", None, user["epoch"]):
        raise HTTPException(404)
    searchable = await decide(db, user, row.revision, "search", None, user["epoch"])
    alternate = None
    if searchable and user.get("role") == "reviewer" and settings.auth_mode == "local":
        alternate = await db.scalar(
            select(u.language).where(
                within(t.uploads, user),
                u.revision_id == row.revision,
                u.kind == "alternate_subtitle",
                u.principal_id == user["principal_id"],
            )
        )
    return {
        "asset_id": row.id,
        "mime": row.mime,
        "speech": speech_enabled(),
        **(await coverage(db, user, row.revision) if searchable else {}),
        "alternate_language": alternate,
        "local_retrieval": enabled(),
        "revision_id": row.revision,
        "duration_ms": row.duration_ms,
        "maps": [{"source_start": 0, "output_start": 0, "end": row.duration_ms}],
    }
