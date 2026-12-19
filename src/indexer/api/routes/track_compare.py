"""Bounded, request-only similarity checks for reviewed, non-personal media."""

import asyncio
import json

from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.deps import within
from indexer.db import tables as t
from indexer.policy.tracks import PYTHON, permitted
from indexer.storage import store
from indexer.storage.local import Local

_busy = asyncio.Semaphore(1)


async def compare(db, user, source, kind, fragment, query):
    k, f, d = t.tracks.c, t.fragments.c, t.detections.c
    query = (
        query.join(t.fragments, f.track_id == k.id)
        .where(within(t.fragments, user), k.state == "estimated")
        .add_columns(
            f.id.label("fragment_id"),
            f.start_ms,
            f.end_ms,
            select(d.box)
            .where(within(t.detections, user), d.fragment_id == f.id)
            .order_by(d.pts)
            .limit(1)
            .correlate(t.fragments)
            .scalar_subquery()
            .label("box"),
        )
    )
    if kind == "voice":
        query = query.join(t.turns, t.turns.c.fragment_id == f.id).where(
            within(t.turns, user), t.turns.c.overlap_group.is_(None), f.end_ms - f.start_ms >= 1000
        )
    anchor = (await db.execute(query.where(f.id == fragment))).first()
    if not anchor:
        raise HTTPException(404)
    start = anchor.start_ms // 300000 * 300000
    candidates = (
        query.where(
            f.start_ms >= start,
            f.end_ms <= start + 300000,
            k.id != anchor.id,
            (f.start_ms >= anchor.end_ms) | (f.end_ms <= anchor.start_ms),
        )
        .distinct(k.id)
        .order_by(k.id, (f.end_ms - f.start_ms).desc(), f.id)
        .limit(512)
    )
    others = (await db.execute(candidates)).all()
    inputs = [anchor, *others[:511]]
    if not others:
        return {"items": [], "limited": False}
    r = t.renditions.c
    row = (
        await db.execute(
            select(t.renditions).where(within(t.renditions, user), r.revision_id == source.id)
        )
    ).one()
    backend = store()
    if not isinstance(backend, Local) or backend.stat(row.object_ref) != (row.size, row.version):
        raise HTTPException(409)
    values = [
        {"start_ms": item.start_ms, "end_ms": item.end_ms, "box": item.box} for item in inputs
    ]
    if _busy.locked():
        raise HTTPException(429)
    async with _busy:
        try:
            proc = await asyncio.create_subprocess_exec(
                str(PYTHON.resolve()),
                "-m",
                "tools.track_compare",
                kind,
                str(backend.path(row.object_ref)),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            raise HTTPException(503) from None
        task = asyncio.create_task(proc.communicate(json.dumps(values).encode()))
        try:
            async with asyncio.timeout(120):
                while not task.done():
                    if not (await asyncio.wait([task], timeout=2))[0] and not await permitted(
                        db, user, source.id, kind
                    ):
                        raise HTTPException(404)
                output, _ = task.result()
        except TimeoutError:
            raise HTTPException(504) from None
        finally:
            if proc.returncode is None:
                proc.kill()
                await task
    if proc.returncode:
        raise HTTPException(503)
    indices = json.loads(output)
    if not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    if indices is None:
        return {"items": [], "limited": False, "unusable": True}
    # Re-read authorized rows after inference, including names and group edits.
    ids = [inputs[i].fragment_id for i in indices]
    valid = {
        row.fragment_id: row for row in await db.execute(query.where(f.id.in_([fragment, *ids])))
    }
    if fragment not in valid:
        raise HTTPException(404)
    seen = {valid[fragment].group_id}
    result = []
    for item_id in ids:
        item = valid.get(item_id)
        if item and item.group_id not in seen:
            seen.add(item.group_id)
            result.append(dict(item._mapping, video_id=source.video_id, title=source.title))
    return {"items": result, "limited": len(others) > 511}
