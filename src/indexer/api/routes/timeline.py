"""A bounded player timeline projected from current, permitted track evidence."""

from uuid import UUID

from fastapi import Depends, HTTPException

from indexer.api.deps import library, require, transaction, within
from indexer.db import tables as t
from indexer.policy.tracks import permitted

from .masks import measured_ms, measurement_clock, measurements
from .tracks import published, recordings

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
                    measurement_clock().between(start_ms - 201, end),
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
