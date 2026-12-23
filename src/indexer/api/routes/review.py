import asyncio
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Response
from pydantic import Field
from sqlalchemy import func, select

from indexer.api.deps import latest_revision, library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media.decode import frames
from indexer.media.refine import transitions
from indexer.policy.decide import decide
from indexer.search.cues import active_ids
from indexer.storage import store
from indexer.storage.local import Local
from indexer.worker.scheduler import digest, event


@contextmanager
def playback_path(row):
    if not row.mime.startswith("video/"):
        raise HTTPException(422, "Audio only")
    backend = store()
    if isinstance(backend, Local):
        if backend.stat(row.object_ref) != (row.size, row.version):
            raise HTTPException(409)
        yield backend.path(row.object_ref)
        return
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "preview.mp4"
        with path.open("xb") as out:
            for start in range(0, row.size, 4 * 1024**2):
                out.write(
                    backend.read_range(
                        row.object_ref, start, min(row.size, start + 4 * 1024**2), row.version
                    )
                )
        yield path


def inspect_video(row, at_ms, direction):
    with playback_path(row) as path, ExitStack() as cleanup:
        start = max(0, at_ms - 2000)
        end = min(row.duration_ms, at_ms + 2000)
        if not start <= at_ms < end:
            raise HTTPException(422)
        decoded = frames(path, start, end, allowed=(0, row.duration_ms))
        cleanup.callback(decoded.close)
        if direction == "refine":
            samples = (
                (time, frame.to_ndarray(format="rgb24")[:, :, 2].mean() > 100)
                for time, frame in decoded
            )
            return {
                "brackets": [
                    {
                        "lower": int(lo) if lo is not None else None,
                        "upper": int(hi),
                        "present": present,
                    }
                    for lo, hi, present in transitions(samples)
                ]
            }
        previous = None
        for time, frame in decoded:
            item = {
                "pts": str(frame.pts),
                "elapsed_ms": round(time),
                "tb_num": frame.time_base.numerator,
                "tb_den": frame.time_base.denominator,
            }
            if round(time) < at_ms:
                previous = item
            elif direction == "previous":
                break
            elif round(time) > at_ms or direction == "at-or-after":
                return item
        if previous and direction == "previous":
            return previous
        raise HTTPException(404)


@library.get("/videos/{video_id}/frame")
async def frame(
    video_id: UUID,
    at_ms: int,
    direction: Literal["previous", "next", "at-or-after", "refine"],
    user=Depends(require("read")),
    db=Depends(transaction),
):
    row = (
        await db.execute(
            select(t.renditions, t.revisions.c.duration_ms)
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(
                latest_revision(user),
                within(t.renditions, user),
                t.revisions.c.video_id == video_id,
            )
        )
    ).first()
    if not row or not await decide(db, user, row.revision_id, "playback", None, user["epoch"]):
        raise HTTPException(404)
    return await asyncio.to_thread(inspect_video, row, at_ms, direction)


class Edit(Contract):
    target_id: UUID
    expected_epoch: str
    expected_revision: int = Field(ge=0)
    action: Literal["subtitle", "undo"]
    reason_code: Literal["reviewed_text", "revert"]
    text: str = Field(max_length=1000)


c = t.corrections.c
o = t.observations.c


def projected_text():
    latest = (
        select(c.patch["text"].astext)
        .where(c.target_ref == o.id, c.library_id == o.library_id, c.tenant_id == o.tenant_id)
        .order_by(c.new_revision.desc())
        .limit(1)
        .correlate(t.observations)
    )
    return func.coalesce(latest.scalar_subquery(), o.text)


def projected_revision():
    return func.coalesce(
        select(func.max(c.new_revision))
        .where(c.target_ref == o.id, c.library_id == o.library_id, c.tenant_id == o.tenant_id)
        .correlate(t.observations)
        .scalar_subquery(),
        0,
    )


@library.post("/corrections")
async def edit(
    body: Edit,
    response: Response,
    idempotency_key: str = Header(min_length=1, max_length=100),
    if_match: str = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    epoch = await db.scalar(
        select(t.libraries.c.epoch).where(t.libraries.c.id == user["library_id"]).with_for_update()
    )
    if str(epoch) != body.expected_epoch or epoch != user["epoch"]:
        raise HTTPException(412)
    row = (
        await db.execute(
            select(t.observations)
            .where(within(t.observations, user), o.id == body.target_id, o.channel == "subtitle")
            .with_for_update()
        )
    ).first()
    if not row or not await decide(db, user, row.revision_id, "process", None, epoch):
        raise HTTPException(404)
    repeated = (
        await db.execute(
            select(t.corrections).where(
                within(t.corrections, user),
                c.actor == user["principal_id"],
                c.idempotency_key == idempotency_key,
            )
        )
    ).first()
    signature = digest(body.model_dump())
    if repeated:
        if repeated.patch["digest"] != signature:
            raise HTTPException(409)
        return {"revision": repeated.new_revision}
    # The library lock also guards publication. A previously opened tab
    # must not write a new edit against a retired transcript partition.
    if not await db.scalar(active_ids(user, row.revision_id).where(o.id == row.id)):
        raise HTTPException(412, "The transcript has been replaced")
    latest = (
        await db.execute(
            select(t.corrections)
            .where(within(t.corrections, user), c.target_ref == row.id)
            .order_by(c.new_revision.desc())
            .limit(1)
        )
    ).first()
    number = latest.new_revision if latest else 0
    if body.expected_revision != number or if_match != f'"{number}"':
        raise HTTPException(412)
    value = body.text.strip()
    if body.action == "undo":
        if not latest:
            raise HTTPException(409)
        value = latest.patch["before"]
    if not value:
        raise HTTPException(422)
    before = latest.patch["text"] if latest else row.text
    await db.execute(
        t.corrections.insert().values(
            **scope(user),
            actor=user["principal_id"],
            target_ref=row.id,
            expected_revision=number,
            new_revision=number + 1,
            patch={"text": value, "before": before, "digest": signature},
            action=body.action,
            reason_code=body.reason_code,
            supersedes=latest.id if latest else None,
            idempotency_key=idempotency_key,
        )
    )
    await event(db, user, "track.corrected", row.id)
    response.headers["ETag"] = f'"{number + 1}"'
    return {"revision": number + 1}


@library.get("/graph/evidence")
async def evidence(
    video_id: UUID | None = None, user=Depends(require("read")), db=Depends(transaction)
):
    from indexer.providers.local import image_space

    from .search import snapshot
    from .tracks import matches

    generation = await snapshot(db, user)
    rows = await db.execute(
        select(
            o.id,
            o.revision_id,
            o.start_ms,
            o.end_ms,
            o.language,
            o.provenance,
            projected_revision().label("version"),
            t.sources.c.title,
            t.sources.c.id.label("video_id"),
            projected_text().label("text"),
        )
        .join(t.revisions, t.revisions.c.id == o.revision_id)
        .join(t.sources, t.sources.c.id == t.revisions.c.video_id)
        .join(t.publications, t.publications.c.partition_id == o.partition_id)
        .where(
            within(t.observations, user),
            latest_revision(user),
            within(t.sources, user),
            within(t.publications, user),
            t.publications.c.generation_id == generation,
            o.channel == "subtitle",
            t.sources.c.state == "published",
            *([t.sources.c.id == video_id] if video_id else []),
        )
        .order_by(t.sources.c.created_at.desc(), o.start_ms, o.id)
        .limit(101)
    )
    items = []
    for row in rows.mappings():
        if await decide(db, user, row.revision_id, "search", generation, user["epoch"]):
            items.append(dict(row))
    limited = len(items) > 100
    items = items[:100]
    if not generation:
        return {"items": [], "limited": False, "epoch": str(user["epoch"])}
    # Graph labels and intervals use the same current approvals as clip search.
    # None of the track keys represent identity across recordings.
    for channel in ("face", "voice", "mask", "scene", "ocr", "object", "sound"):
        page = await matches(db, user, channel, video_ids=[video_id] if video_id else [], limit=16)
        limited |= page["more"]
        for hit in page["items"]:
            items.append(
                {
                    "id": hit["fragment_id"],
                    "track_id": hit["group_id"],
                    "channel": channel,
                    "title": hit["title"],
                    "video_id": hit["video_id"],
                    "text": hit["label"],
                    "language": "und",
                    "version": 0,
                    "start_ms": hit["start_ms"],
                    "end_ms": hit["end_ms"],
                }
            )

    # Supply an entry point for silent videos even before optional track jobs.
    f, r, v = t.frame_batches.c, t.revisions.c, t.sources.c
    first = (
        select(f.revision_id, f.times_ms, v.title, v.id.label("video_id"), r.duration_ms)
        .join(t.revisions, r.id == f.revision_id)
        .join(t.sources, v.id == r.video_id)
        .where(
            within(t.frame_batches, user),
            latest_revision(user),
            within(t.sources, user),
            v.state == "published",
            f.ordinal == 0,
            f.space == image_space(),
            *([v.id == video_id] if video_id else []),
        )
        .order_by(v.created_at.desc(), v.id)
    )
    frame_count = 0
    for row in await db.execute(first):
        if (
            not row.times_ms
            or not await decide(db, user, row.revision_id, "search", generation, user["epoch"])
            or not await decide(db, user, row.revision_id, "playback", None, user["epoch"])
        ):
            continue
        if frame_count == 16:
            limited = True
            break
        ms = row.times_ms[0]
        if 0 <= ms < row.duration_ms:
            items.append(
                {
                    "id": f"frame/{row.revision_id}",
                    "channel": "frame",
                    "title": row.title,
                    "video_id": row.video_id,
                    "text": "First indexed frame",
                    "language": "und",
                    "version": 0,
                    "start_ms": ms,
                    "end_ms": ms + 1,
                }
            )
            frame_count += 1
    return {"items": items, "limited": limited, "epoch": str(user["epoch"])}
