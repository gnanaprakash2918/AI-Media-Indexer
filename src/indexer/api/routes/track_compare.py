"""Bounded, request-only similarity checks for reviewed, non-personal media."""

import asyncio
import json
import logging

from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.deps import within
from indexer.db import tables as t
from indexer.media import grouping
from indexer.policy.tracks import PYTHON, permitted
from indexer.storage import store
from indexer.storage.local import Local
from indexer.telemetry import emit, tracked

_busy = asyncio.Semaphore(1)


@tracked
async def compare(
    db, user, source, kind, fragment, window_ms, query, *, offset=0, disconnected=None
):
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
    inputs = []
    candidates = query
    if fragment:
        anchor = (await db.execute(query.where(f.id == fragment))).first()
        if not anchor:
            raise HTTPException(404)
        inputs.append(anchor)
        candidates = candidates.where(
            k.id != anchor.id, (f.start_ms >= anchor.end_ms) | (f.end_ms <= anchor.start_ms)
        )
    else:
        if offset or (window_ms is not None and window_ms >= source.duration_ms):
            raise HTTPException(422)
        if window_ms is not None:
            start = window_ms // 300000 * 300000
            candidates = candidates.where(f.start_ms >= start, f.end_ms <= start + 300000)
    candidates = (
        candidates.distinct(k.id).order_by(k.id, (f.end_ms - f.start_ms).desc(), f.id).subquery()
    )
    candidates = (
        select(candidates)
        .distinct(candidates.c.group_id)
        .order_by(candidates.c.group_id, candidates.c.start_ms, candidates.c.id)
        .subquery()
    )
    page = select(candidates).order_by(candidates.c.start_ms, candidates.c.id)
    size = 64 if fragment else 512
    if fragment:
        page = page.where(candidates.c.group_id != inputs[0].group_id)
    rows = (await db.execute(page.offset(offset).limit(size + 1))).all()
    limited = len(rows) > size
    inputs.extend(rows[:size])
    if len(inputs) < 2:
        return {"items": [], "clusters": [], "limited": limited}
    r = t.renditions.c
    row = (
        await db.execute(
            select(t.renditions).where(within(t.renditions, user), r.revision_id == source.id)
        )
    ).one()
    backend = store()
    try:
        if not isinstance(backend, Local) or backend.stat(row.object_ref) != (
            row.size,
            row.version,
        ):
            raise HTTPException(409)
    except OSError:
        raise HTTPException(409) from None
    if not grouping.available(kind):
        grouping.unavailable(kind)
        raise HTTPException(503)
    values = [
        {"start_ms": item.start_ms, "end_ms": item.end_ms, "box": item.box} for item in inputs
    ]
    if _busy.locked():
        raise HTTPException(429, headers={"Retry-After": "1"})
    async with _busy:
        emit("grouping.started", stage=kind, candidates=len(inputs))
        try:
            proc = await asyncio.create_subprocess_exec(
                str(PYTHON.resolve()),
                "-m",
                "tools.track_compare",
                kind,
                str(backend.path(row.object_ref)),
                "anchor" if fragment else "clusters",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            grouping.unavailable(kind)
            raise HTTPException(503) from None
        task = asyncio.create_task(proc.communicate(json.dumps(values).encode()))
        try:
            async with asyncio.timeout(120):
                while not task.done():
                    if (await asyncio.wait([task], timeout=1))[0]:
                        break
                    if disconnected and await disconnected():
                        raise HTTPException(499)
                    if not await permitted(db, user, source.id, kind):
                        raise HTTPException(404)
                output, _ = task.result()
        except TimeoutError:
            emit("grouping.unavailable", logging.WARNING, stage=kind, reason="timeout")
            raise HTTPException(504) from None
        finally:
            if proc.returncode is None:
                proc.kill()
                await task
    if proc.returncode:
        emit("provider.failed", logging.ERROR, provider=kind, exit_code=abs(proc.returncode))
        raise HTTPException(503)
    try:
        indices = json.loads(output)
    except ValueError:
        emit("grouping.unavailable", logging.ERROR, stage=kind, reason="invalid")
        raise HTTPException(503) from None
    if not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    emit("grouping.complete", stage=kind, candidates=len(inputs), results=len(indices or []))
    if indices is None:
        return {"items": [], "limited": False, "unusable": True}
    # Re-read authorized rows after inference, including names and group edits.
    batches = [indices] if fragment else indices
    ids = [inputs[i].fragment_id for batch in batches for i in batch]
    valid = {
        row.fragment_id: row for row in await db.execute(query.where(f.id.in_([fragment, *ids])))
    }
    if fragment and fragment not in valid:
        raise HTTPException(404)
    seen = {valid[fragment].group_id} if fragment else set()
    result = []
    for batch in batches:
        matches = []
        for i in batch:
            item = valid.get(inputs[i].fragment_id)
            if item and item.group_id not in seen:
                seen.add(item.group_id)
                matches.append(dict(item._mapping, video_id=source.video_id, title=source.title))
        if fragment or len(matches) > 1:
            result.append(matches)
    return {
        "items": result[0] if fragment else [],
        "clusters": [] if fragment else result,
        "limited": limited,
        "next_offset": offset + size if fragment and limited else None,
        "compared": len(rows[:size]),
    }
