"""Short silent edits of owned, fully reviewed local renditions."""

import asyncio
import base64
import hashlib
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from io import BytesIO
from typing import Literal
from uuid import UUID

import av
from fastapi import Depends, HTTPException
from PIL import Image, ImageFilter
from pydantic import Field, model_validator
from sqlalchemy import func, select

from indexer.api.deps import library, read_access, read_db, scope, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media.decode import frames
from indexer.policy.tracks import permitted
from indexer.search.track_queries import recordings
from indexer.worker.scheduler import digest

from .exports import record
from .review import playable, playback_path

reviewer = Depends(read_access("review"))


class Region(Contract):
    operation: Literal["redact", "inpaint", "blur"]
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    x: int = Field(ge=0, strict=True)
    y: int = Field(ge=0, strict=True)
    width: int = Field(gt=0, strict=True)
    height: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def short(self):
        if not 0 < self.end_ms - self.start_ms <= 5000:
            raise ValueError("Choose up to five seconds")
        return self


class ReviewedRegion(Contract):
    region: Region
    decision: Literal["reviewed_entire_silent_nonpersonal_clip"]


def fill(image, box):
    """Interpolate inward from the surrounding edges. No original interior is used."""
    x, y, r, b = box
    if min(x, y) < 1 or r >= image.width or b >= image.height:
        raise HTTPException(422)
    size = (r - x, b - y)
    vertical = Image.new("RGB", (size[0], 2))
    vertical.paste(image.crop((x, y - 1, r, y)), (0, 0))
    vertical.paste(image.crop((x, b, r, b + 1)), (0, 1))
    horizontal = Image.new("RGB", (2, size[1]))
    horizontal.paste(image.crop((x - 1, y, x, b)), (0, 0))
    horizontal.paste(image.crop((r, y, r + 1, b)), (1, 0))
    mode = Image.Resampling.BILINEAR
    image.paste(Image.blend(vertical.resize(size, mode), horizontal.resize(size, mode), 0.5), box)


def blur(image, box):
    """A cosmetic effect. Do not rely on it to hide identifying details."""
    tile = image.crop(box)
    radius = min(32, max(2, min(tile.size) / 6))
    image.paste(tile.filter(ImageFilter.GaussianBlur(radius)), box)


def render(path, duration, edit):
    if edit.end_ms > duration:
        raise HTTPException(422)
    buf = BytesIO()
    box = (edit.x, edit.y, edit.x + edit.width, edit.y + edit.height)
    with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
        video = source.streams.video[0]
        rate = video.average_rate
        codec = video.codec_context
        if not rate or not 1 <= rate <= 60 or codec.width * codec.height > 1920 * 1080:
            raise HTTPException(422)
    count = 0
    with av.open(buf, "w", format="mp4") as output:
        stream = output.add_stream(
            "libx264", rate=rate, options={"threads": "1", "preset": "veryfast", "crf": "17"}
        )
        encoder = stream.codec_context
        encoder.pix_fmt = "yuv420p"
        for tick, frame in frames(path, edit.start_ms, edit.end_ms, allowed=(0, duration)):
            # Reject cadence changes or partial frames instead of silently retiming them.
            if abs(tick - edit.start_ms - 1000 * count / rate) > 1 or count >= 300:
                raise HTTPException(422)
            picture = frame.to_image()
            if frame.rotation:
                picture = picture.rotate(frame.rotation, expand=True)
            if not count:
                encoder.width, encoder.height = picture.size
            if (
                picture.size != (encoder.width, encoder.height)
                or picture.width % 2
                or picture.height % 2
                or box[2] > picture.width
                or box[3] > picture.height
            ):
                raise HTTPException(422)
            if edit.operation == "redact":
                picture.paste("black", box)
            elif edit.operation == "blur":
                blur(picture, box)
            else:
                fill(picture, box)
            clean = av.VideoFrame.from_image(picture)
            clean.pts = count
            clean.time_base = Fraction(1, 1) / rate
            count += 1
            for packet in stream.encode(clean):
                output.mux(packet)
            if buf.tell() > 16 * 1024**2:
                raise HTTPException(413)
        if not count or abs(count * 1000 / rate - (edit.end_ms - edit.start_ms)) > 1:
            raise HTTPException(422)
        for packet in stream.encode():
            output.mux(packet)
    data = buf.getvalue()
    if len(data) > 16 * 1024**2:
        raise HTTPException(413)
    return data


def generate(row, edit):
    with playback_path(row) as path:
        return render(path, row.duration_ms, edit)


async def material(db, user, video_id, edit):
    source = (await db.execute(recordings(user, "face").where(t.sources.c.id == video_id))).first()
    if not source or not await permitted(db, user, source.id):
        raise HTTPException(404)
    row = await playable(video_id, user, db)
    data = await asyncio.to_thread(generate, row, edit)
    manifest = digest(
        [
            video_id,
            row.revision_id,
            row.version,
            user["epoch"],
            edit.model_dump(),
            hashlib.sha256(data).hexdigest(),
        ]
    )
    return data, manifest


@library.post("/videos/{video_id}/regions", status_code=201)
async def preview_region(video_id: UUID, body: Region, user=reviewer, db=read_db):
    data, manifest = await material(db, user, video_id, body)
    until = datetime.now(UTC) + timedelta(minutes=5)
    key = await db.scalar(
        t.exports.insert()
        .values(
            **scope(user),
            principal_id=user["principal_id"],
            epoch=user["epoch"],
            purpose=body.operation,
            state="preview",
            manifest_ref=manifest,
            expires_at=until,
        )
        .returning(t.exports.c.id)
    )
    await record(db, user, key, "region.preview")
    return {
        "id": key,
        "expires_at": until,
        "silent": True,
        "content": base64.b64encode(data).decode(),
    }


@library.post("/videos/{video_id}/regions/{export_id}/download")
async def download_region(
    video_id: UUID,
    export_id: UUID,
    body: ReviewedRegion,
    user=reviewer,
    db=read_db,
):
    e = t.exports.c
    active = (
        within(t.exports, user),
        e.id == export_id,
        e.principal_id == user["principal_id"],
        e.epoch == user["epoch"],
        e.expires_at > func.clock_timestamp(),
        e.state == "preview",
        e.purpose == body.region.operation,
    )
    manifest = await db.scalar(select(e.manifest_ref).where(*active).with_for_update())
    if not manifest:
        raise HTTPException(404)
    data, current = await material(db, user, video_id, body.region)
    if manifest != current:
        raise HTTPException(409)
    if not await db.scalar(
        t.exports.update().where(*active).values(state="delivered").returning(e.id)
    ):
        raise HTTPException(404)
    await record(db, user, export_id, "region.download")
    return {
        "filename": body.region.operation + "-silent.mp4",
        "content": base64.b64encode(data).decode(),
    }
