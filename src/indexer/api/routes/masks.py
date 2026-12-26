import hashlib
import json
from typing import Literal
from uuid import UUID

from fastapi import Depends, Header, HTTPException
from pydantic import Field, model_validator
from sqlalchemy import BigInteger, cast, select

from indexer.api.deps import library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media.tracking import MAX_TRACK_GAP_MS, validate_box
from indexer.policy.tracks import permitted
from indexer.providers.mask import installed
from indexer.search.track_labels import revision
from indexer.search.track_queries import published, recordings
from indexer.storage import store
from indexer.storage.purge import schedule, sweep
from indexer.worker.scheduler import enqueue
from indexer.worker.stages.mask import MAX_BYTES

k = t.tracks.c
p = t.mask_prompts.c
c = t.mask_chunks.c
j = t.jobs.c


class Prompt(Contract):
    at_ms: int = Field(strict=True, ge=0)
    duration_ms: int = Field(strict=True, ge=100, le=5000)
    reverse: bool = False
    follow: bool = Field(default=False, strict=True)
    detection_id: UUID | None = None
    box: tuple[float, float, float, float]
    points: tuple[tuple[float, float, Literal[0, 1]], ...] = Field(default=(), max_length=16)
    label: str = Field(min_length=1, max_length=64)
    decision: Literal["reviewed_local_nonpersonal"]

    @model_validator(mode="after")
    def bounds(self):
        validate_box(self.box)
        if self.follow and self.duration_ms != 5000:
            raise ValueError("Follow mode uses five-second windows")
        x, y, r, b = self.box
        if (
            not self.label.strip()
            or min(r - x, b - y) < 0.005
            or any(not (0 <= a <= 1 and 0 <= v <= 1) for a, v, _ in self.points)
        ):
            raise ValueError("Invalid prompt")
        return self


async def source(db, user, video, lock=False):
    sql = recordings(user, "face").where(t.sources.c.id == video)
    if lock:
        sql = sql.with_for_update(of=t.revisions)
    row = (await db.execute(sql)).first()
    if not row or not await permitted(db, user, row.id):
        raise HTTPException(404)
    return row


def measurements(user, rev):
    f, d = t.fragments.c, t.detections.c
    return (
        published(user, rev, "face")
        .join(t.fragments, f.track_id == k.id)
        .join(t.detections, d.fragment_id == f.id)
        .where(
            within(t.fragments, user),
            within(t.detections, user),
            d.status == "observed",
            d["class"] == "face",
            k.state == "estimated",
        )
        .add_columns(d.id.label("detection_id"), f.id.label("fragment_id"), d.box, d.pts)
    )


def measurement_clock():
    d = t.detections.c
    return (
        d.pts
        * cast(d.box["tb"][0].astext, BigInteger)
        * 1000
        / cast(d.box["tb"][1].astext, BigInteger)
    )


def measured_ms(row):
    num, den = row.box["tb"]
    return round(row.pts * num * 1000 / den)


@library.get("/videos/{video_id}/face-anchors")
async def anchors(
    video_id: UUID,
    at_ms: int = 0,
    fragment_id: UUID | None = None,
    detection_id: UUID | None = None,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    row = await source(db, user, video_id)
    if not 0 <= at_ms < row.duration_ms:
        raise HTTPException(422)
    if not await permitted(db, user, row.id, "face"):
        return {"items": [], "available": False}
    query = measurements(user, row.id)
    f, d = t.fragments.c, t.detections.c
    if detection_id:
        query = query.where(d.id == detection_id)
    if fragment_id:
        query = query.where(f.id == fragment_id).order_by(d.pts).limit(1)
    else:
        # Show measured faces only within this fragment. Selecting one snaps to its sample.
        ms = measurement_clock()
        query = query.where(
            f.start_ms <= at_ms,
            f.end_ms > at_ms,
            ms.between(at_ms - MAX_TRACK_GAP_MS - 1, at_ms + 1),
        ).order_by(d.pts.desc(), k.id)
    faces: dict[UUID, dict] = {}
    for item in await db.execute(query):
        at = measured_ms(item)
        if fragment_id or 0 <= at_ms - at < MAX_TRACK_GAP_MS:
            faces.setdefault(
                item.id,
                {
                    "detection_id": item.detection_id,
                    "at_ms": at,
                    "box": item.box["xyxy"],
                    "label": item.label,
                },
            )
    return {"items": list(faces.values()), "available": True}


@library.post("/videos/{video_id}/masks", status_code=202)
async def start(
    video_id: UUID,
    body: Prompt,
    idempotency_key: UUID = Header(),
    user=Depends(require("review")),
    db=Depends(transaction),
):
    row = await source(db, user, video_id, True)
    if body.at_ms >= row.duration_ms:
        raise HTTPException(422)
    if body.detection_id:
        if not await permitted(db, user, row.id, "face"):
            raise HTTPException(404)
        detection = (
            await db.execute(
                measurements(user, row.id).where(t.detections.c.id == body.detection_id)
            )
        ).first()
        if not detection or measured_ms(detection) != body.at_ms:
            raise HTTPException(409)
    if not installed():
        raise HTTPException(503)
    if not await permitted(db, user, row.id, "mask"):
        await db.execute(
            t.reviews.insert().values(
                **scope(user),
                revision_id=row.id,
                reviewer=user["principal_id"],
                purpose="mask",
                modality="video",
                decision="nonpersonal",
                start_ms=0,
                end_ms=row.duration_ms,
                epoch=user["epoch"],
            )
        )
    job = await enqueue(db, user, user["epoch"], "mask", str(idempotency_key), row.id)
    args = body.model_dump(mode="json", exclude_none=True)
    old = await db.scalar(select(p.points).where(within(t.mask_prompts, user), p.track_id == job))
    if old is not None:
        if {"follow": False, **old} != args:
            raise HTTPException(409)
    else:
        await db.execute(
            t.tracks.insert().values(
                **scope(user),
                id=job,
                kind="mask",
                session_id=job,
                revision_id=row.id,
                label=body.label.strip(),
                birth_key="selection",
                state="pending",
            )
        )
        await db.execute(
            t.mask_prompts.insert().values(
                **scope(user),
                track_id=job,
                revision=1,
                anchor_pts=body.at_ms,
                points=args,
                box=args["box"],
            )
        )
    return {"job_id": job}


def query(user, rev):
    return (
        select(
            k.id,
            k.label,
            revision(user),
            j.state,
            k.state.label("reason"),
            p.points.label("prompt"),
            t.fragments.c.start_ms,
            t.fragments.c.end_ms,
            p.id.label("prompt_id"),
        )
        .join(t.jobs, j.id == k.id)
        .join(t.mask_prompts, p.track_id == k.id)
        .outerjoin(t.fragments, t.fragments.c.track_id == k.id)
        .where(
            within(t.tracks, user),
            within(t.jobs, user),
            within(t.mask_prompts, user),
            k.kind == "mask",
            k.revision_id == rev,
            j.revision_id == rev,
            j.epoch == user["epoch"],
            j.stage == "mask",
        )
    )


@library.get("/videos/{video_id}/masks")
async def listing(video_id: UUID, user=Depends(require("review")), db=Depends(transaction)):
    row = await source(db, user, video_id)
    items = []
    if await permitted(db, user, row.id, "mask"):
        for item in (
            await db.execute(query(user, row.id).order_by(k.created_at.desc()))
        ).mappings():
            record = {key: value for key, value in item.items() if key != "prompt_id"}
            record["prompt"] = dict(item["prompt"], label=item["label"])
            items.append(record)
    return {"available": installed(), "items": items}


@library.get("/videos/{video_id}/masks/{track}")
async def overlay(
    video_id: UUID,
    track: UUID,
    at_ms: int | None = None,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    row = await source(db, user, video_id)
    if not await permitted(db, user, row.id, "mask"):
        raise HTTPException(404)
    item = (
        await db.execute(query(user, row.id).where(k.id == track, j.state == "committed"))
    ).first()
    if not item or item.start_ms is None:
        raise HTTPException(404)
    chunks = select(t.mask_chunks).where(within(t.mask_chunks, user), c.prompt_id == item.prompt_id)
    if at_ms is not None:
        chunk = (
            await db.execute(chunks.where(c.start_ms <= at_ms, c.end_ms > at_ms))
        ).one_or_none()
        if not chunk:
            raise HTTPException(404)
        return read_chunk(chunk)
    pages = (await db.execute(chunks.order_by(c.start_ms))).all()
    if not pages:
        raise HTTPException(404)
    data = read_chunk(pages[0])
    data["reason"] = item.reason
    if len(pages) > 1:
        data["ranges"] = [[page.start_ms, page.end_ms] for page in pages]
        data["last"] = read_chunk(pages[-1])["frames"][-1]
    return data


def read_chunk(item):
    backend = store()
    size, version = backend.stat(item.object_ref)
    if not 0 < size <= MAX_BYTES:
        raise HTTPException(409)
    data = backend.read_range(item.object_ref, 0, size, version)
    if item.codec != "png-alpha/" + hashlib.sha256(data).hexdigest():
        raise HTTPException(409)
    return json.loads(data)


@library.delete("/videos/{video_id}/masks/{track}", status_code=204)
async def remove(
    video_id: UUID, track: UUID, user=Depends(require("review")), db=Depends(transaction)
):
    row = await source(db, user, video_id, True)
    item = (
        await db.execute(query(user, row.id).where(k.id == track).with_for_update(of=t.jobs))
    ).first()
    if not item or not await permitted(db, user, row.id, "mask"):
        raise HTTPException(404)
    if item.state not in ("committed", "cancelled", "failed"):
        raise HTTPException(409)
    keys = await purge_masks(db, user, row.id, track)
    task = await schedule(db, scope(user), set(keys))
    await db.execute(
        t.fragments.delete().where(within(t.fragments, user), t.fragments.c.track_id == track)
    )
    await db.execute(
        t.corrections.delete().where(
            within(t.corrections, user),
            t.corrections.c.action == "label_track",
            t.corrections.c.target_ref == track,
        )
    )
    await db.execute(t.tracks.delete().where(within(t.tracks, user), k.id == track))
    await db.execute(
        t.attempts.delete().where(within(t.attempts, user), t.attempts.c.job_id == track)
    )
    await db.execute(
        t.receipts.delete().where(
            within(t.receipts, user),
            t.receipts.c.work_key.in_(select(j.work_key).where(j.id == track)),
        )
    )
    await db.execute(t.jobs.delete().where(within(t.jobs, user), j.id == track))
    await db.commit()
    await sweep(task)


async def purge_masks(db, user, rev, track=None):
    ids = select(k.id).where(within(t.tracks, user), k.revision_id == rev, k.kind == "mask")
    if track:
        ids = ids.where(k.id == track)
    prompts = select(p.id).where(within(t.mask_prompts, user), p.track_id.in_(ids))
    chunks = select(c.id).where(within(t.mask_chunks, user), c.prompt_id.in_(prompts))
    keys = list(await db.scalars(select(c.object_ref).where(c.id.in_(chunks))))
    await db.execute(
        t.mask_reviews.delete().where(
            within(t.mask_reviews, user), t.mask_reviews.c.chunk_id.in_(chunks)
        )
    )
    await db.execute(t.mask_chunks.delete().where(c.id.in_(chunks)))
    await db.execute(t.mask_prompts.delete().where(p.id.in_(prompts)))
    return keys
