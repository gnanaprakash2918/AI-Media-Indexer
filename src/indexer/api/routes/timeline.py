"""A bounded player timeline projected from current, permitted track evidence."""

from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy import func, select

from indexer.api.deps import library, require, transaction, within
from indexer.db import tables as t
from indexer.media.tracking import MAX_TRACK_GAP_MS
from indexer.policy.tracks import permitted
from indexer.search.track_labels import group_id
from indexer.search.track_queries import published, recordings

from .masks import measured_ms, measurement_clock, measurements
from .masks import source as recording_source

f = t.fragments.c
k = t.tracks.c


@library.get("/videos/{video_id}/timeline")
async def timeline(
    video_id: UUID, start_ms: int = 0, user=Depends(require("review")), db=Depends(transaction)
):
    source = (await db.execute(recordings(user, "face").where(t.sources.c.id == video_id))).first()
    if not source:
        source = (
            await db.execute(recordings(user, "voice").where(t.sources.c.id == video_id))
        ).first()
    if not source or not await permitted(db, user, source.id):
        raise HTTPException(404)
    if not 0 <= start_ms < source.duration_ms:
        raise HTTPException(422)
    end = min(start_ms + 15000, source.duration_ms)
    intervals = []
    samples = []
    more = False
    for kind in ("voice", "face", "mask", "scene", "ocr", "object", "sound"):
        if not await permitted(db, user, source.id, kind):
            continue
        spans = (
            published(user, source.id, kind)
            .join(t.fragments, f.track_id == k.id)
            .where(within(t.fragments, user), f.start_ms < end, f.end_ms > start_ms)
            .add_columns(f.id.label("fragment_id"), f.start_ms, f.end_ms)
            .order_by(f.start_ms, f.id)
            .limit(201)
        )
        rows = (await db.execute(spans)).mappings().all()
        intervals.extend(rows[:200])
        more |= len(rows) > 200
        if kind == "face" and rows:
            detections = (
                measurements(user, source.id)
                .where(
                    f.id.in_([item.fragment_id for item in rows[:200]]),
                    measurement_clock().between(start_ms - MAX_TRACK_GAP_MS - 1, end),
                )
                .order_by(t.detections.c.pts, k.id)
                .limit(2001)
            )
            boxes = (await db.execute(detections)).all()
            more |= len(boxes) > 2000
            for item in boxes[:2000]:
                at = measured_ms(item)
                if at < end:
                    samples.append(
                        {
                            "at": at,
                            "fragment_id": item.fragment_id,
                            "box": item.box["xyxy"],
                            "detection_id": item.detection_id,
                        }
                    )
    return {
        "items": sorted(intervals, key=lambda row: row.start_ms),
        "samples": samples,
        "start_ms": start_ms,
        "end_ms": end,
        "more": more,
    }


@library.get("/videos/{video_id}/face-follow/{detection_id}")
async def follow_face(
    video_id: UUID,
    detection_id: UUID,
    start_ms: int = 0,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    """Resolve the selected observation against current recording-local memberships."""
    recording = await recording_source(db, user, video_id)
    rev = recording.id
    if not await permitted(db, user, rev, "face"):
        raise HTTPException(404)
    if not 0 <= start_ms < recording.duration_ms:
        raise HTTPException(422)
    end = min(start_ms + 30000, recording.duration_ms)
    d = t.detections.c
    faces = measurements(user, rev)
    anchor = (
        await db.execute(faces.where(d.id == detection_id).add_columns(group_id(user)))
    ).one_or_none()
    if anchor is None:
        raise HTTPException(404)

    # Resolve the group before paging. A crowded shot should not evict the
    # selected person's observations from the general timeline's first page.
    members = (
        published(user, rev, "face")
        .with_only_columns(k.id)
        .where(k.state == "estimated", group_id(user) == anchor.group_id)
    )
    spans = (
        select(f.id, f.start_ms, f.end_ms)
        .where(within(t.fragments, user), f.track_id.in_(members))
        .subquery()
    )
    a = spans.c.start_ms
    count, previous, following = (
        await db.execute(
            select(
                func.count(spans.c.id),
                func.max(a).filter(a < start_ms),
                func.min(a).filter(a >= end),
            )
        )
    ).one()
    query = (
        faces.add_columns(f.start_ms, f.end_ms)
        .where(
            f.id.in_(select(spans.c.id).where(a < end, spans.c.end_ms > start_ms)),
            measurement_clock().between(start_ms - MAX_TRACK_GAP_MS - 1, end),
        )
        .order_by(d.pts, d.id)
        .limit(2001)
    )
    observations = (await db.execute(query)).all()
    if len(observations) > 2000:
        raise HTTPException(409, "Too many simultaneous face observations")
    samples = []
    # Only carry an observed box to the next sample in its continuous
    # fragment. Never draw beyond the final observed frame or across a cut.
    next_sample: dict[UUID, int] = {}
    for item in reversed(observations):
        at = measured_ms(item)
        stop = min(
            item.end_ms, at + MAX_TRACK_GAP_MS, next_sample.get(item.fragment_id, item.end_ms)
        )
        next_sample[item.fragment_id] = at
        if item.start_ms <= at < end and start_ms < stop:
            samples.append(
                {
                    "at": at,
                    "end": stop,
                    "start": item.start_ms,
                    "fragment_id": item.fragment_id,
                    "box": item.box["xyxy"],
                }
            )
    return {
        "label": anchor.label,
        "group_id": anchor.group_id,
        "appearances": count,
        "previous_ms": previous,
        "next_ms": following,
        "start_ms": start_ms,
        "end_ms": end,
        "samples": samples[::-1],
    }
