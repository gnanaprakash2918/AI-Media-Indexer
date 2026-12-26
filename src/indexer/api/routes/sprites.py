"""Bounded, on-demand thumbnail sheets from the current playback rendition."""

import asyncio
import re
from contextlib import closing
from io import BytesIO
from uuid import UUID

from fastapi import Depends, HTTPException, Response
from PIL import Image, ImageOps

from indexer.api.deps import library, require, transaction
from indexer.media.decode import frames

from .exports import timestamp
from .review import playable, playback_path

WIDTH, HEIGHT, SIDE = 160, 90, 4
COUNT = SIDE * SIDE
HEADERS = {"Cache-Control": "private, no-store"}


def spacing(duration):
    return max(5000, (duration + 9999) // 10000)


def coordinates(index):
    return index % SIDE * WIDTH, index % COUNT // SIDE * HEIGHT


def map_text(duration):
    step = spacing(duration)
    lines = ["WEBVTT", ""]
    for index, start in enumerate(range(0, duration, step)):
        x, y = coordinates(index)
        lines.extend(
            [
                f"{timestamp(start)} --> {timestamp(min(start + step, duration))}",
                f"sprites/sprites_{index // COUNT:04d}.jpg#xywh={x},{y},{WIDTH},{HEIGHT}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def render_sheet(path, duration, sheet):
    step = spacing(duration)
    canvas = Image.new("RGB", (WIDTH * SIDE, HEIGHT * SIDE))
    for index in range(sheet * COUNT, (sheet + 1) * COUNT):
        start = index * step
        if start >= duration:
            break
        with closing(
            frames(path, start, min(duration, start + step), allowed=(0, duration))
        ) as decoded:
            sample = next(decoded, None)
            if sample is None:
                continue
            _, frame = sample
            picture = frame.to_image()
            if frame.rotation:
                picture = picture.rotate(frame.rotation, expand=True)
            canvas.paste(ImageOps.pad(picture, (WIDTH, HEIGHT)), coordinates(index))
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=82)
    return output.getvalue()


def generate(row, sheet):
    with playback_path(row) as path:
        return render_sheet(path, row.duration_ms, sheet)


@library.get("/videos/{video_id}/sprites.vtt", response_class=Response)
async def sprite_map(video_id: UUID, user=Depends(require("read")), db=Depends(transaction)):
    row = await playable(video_id, user, db)
    if not row.mime.startswith("video/"):
        raise HTTPException(404)
    return Response(map_text(row.duration_ms), media_type="text/vtt", headers=HEADERS)


@library.get("/videos/{video_id}/sprites/{sheet_name}", response_class=Response)
async def sprite_sheet(
    video_id: UUID, sheet_name: str, user=Depends(require("read")), db=Depends(transaction)
):
    key = re.fullmatch(r"sprites_([0-9]{4})\.jpg", sheet_name)
    if not key:
        raise HTTPException(404)
    row = await playable(video_id, user, db)
    sheet = int(key[1])
    if (
        not row.mime.startswith("video/")
        or sheet * COUNT * spacing(row.duration_ms) >= row.duration_ms
    ):
        raise HTTPException(404)
    data = await asyncio.to_thread(generate, row, sheet)
    return Response(data, media_type="image/jpeg", headers=HEADERS)
