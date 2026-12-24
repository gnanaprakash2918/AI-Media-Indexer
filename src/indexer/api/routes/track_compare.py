"""Bounded, request-only similarity checks for reviewed, non-personal media."""

import asyncio
import json
import logging
from itertools import batched

from fastapi import HTTPException
from sqlalchemy import case, func, select

from indexer.api.deps import within
from indexer.db import tables as t
from indexer.media import grouping
from indexer.policy.tracks import PYTHON, permitted, voice_method
from indexer.storage import store
from indexer.storage.local import Local
from indexer.telemetry import emit, tracked

_busy = asyncio.Semaphore(1)


async def observations(db, user, kind, tracks):
    f, d, u = t.fragments.c, t.detections.c, t.turns.c
    rows: dict = {}
    for ids in batched(tracks, 4000):
        query = select(f.track_id, f.id.label("fragment"), f.start_ms, f.end_ms).where(
            within(t.fragments, user), f.track_id.in_(ids)
        )
        if kind == "face":
            periods = case((f.end_ms - f.start_ms >= grouping.LONG_FACE_MS, 5), else_=3)
            slices = (
                query.outerjoin(
                    t.detections,
                    (d.fragment_id == f.id)
                    & within(t.detections, user)
                    & (d.status == "observed")
                    & (d["class"] == "face"),
                )
                .add_columns(
                    d.pts,
                    d.box,
                    d.score,
                    func.ntile(periods)
                    .over(partition_by=f.id, order_by=(d.pts, d.id))
                    .label("period"),
                )
                .subquery()
            )
            ranked = select(
                slices,
                func.row_number()
                .over(
                    partition_by=(slices.c.fragment, slices.c.period),
                    order_by=(slices.c.score.desc(), slices.c.pts),
                )
                .label("rank"),
            ).subquery()
            query = select(ranked).where(ranked.c.rank == 1)
        else:
            query = query.outerjoin(
                t.turns, (u.fragment_id == f.id) & within(t.turns, user)
            ).add_columns(u.id.label("turn"), u.overlap_group)
        for item in (await db.execute(query)).mappings():
            row = rows.setdefault(
                item["fragment"],
                {
                    "key": tracks[item["track_id"]]["group_id"],
                    "fragment": item["fragment"],
                    "start_ms": item["start_ms"],
                    "end_ms": item["end_ms"],
                    "uncertain": item.get("turn" if kind == "voice" else "pts") is None,
                    "overlap": item.get("overlap_group") is not None,
                    "detections": [],
                },
            )
            if kind == "face" and item["pts"] is not None:
                row["detections"].append(item)
    return list(rows.values())


def review_inputs(kind, inputs, evidence, fragment, window_ms):
    """Compare all eligible appearances of each group, respecting a selected window."""
    if window_ms is not None and not fragment:
        start = window_ms // 300000 * 300000
        evidence = [
            row for row in evidence if start <= row["start_ms"] and row["end_ms"] <= start + 300000
        ]
    keys, requests = grouping.samples(kind, evidence)
    by_group = dict(zip(keys, requests, strict=True))
    if fragment and inputs[0].group_id not in by_group:
        return [], []
    matched = [item for item in inputs if item.group_id in by_group]
    values = [by_group[item.group_id] for item in matched]
    if fragment:
        # Use the exact clip the reviewer picked. Keep every interval for collision checks.
        anchor = inputs[0]
        if kind == "voice":
            values[0] = {**values[0], "anchor": [anchor.start_ms, anchor.end_ms]}
        else:
            _, selected = grouping.samples(
                kind, [row for row in evidence if row["fragment"] == fragment]
            )
            if not selected:
                return [], []
            values[0] = {**selected[0], "spans": values[0]["spans"]}
    return matched, values


async def infer(kind, path, mode, values, check):
    if _busy.locked():
        raise HTTPException(429, headers={"Retry-After": "1"})
    wespeaker = kind == "voice" and voice_method() != "eres2net"
    async with _busy:
        emit("grouping.started", stage=kind, candidates=len(values))
        try:
            proc = await asyncio.create_subprocess_exec(
                str(PYTHON.resolve()),
                "-m",
                "tools.track_compare",
                kind,
                str(path),
                mode,
                *(["--report"] if kind == "face" and mode != "other-recordings" else []),
                *(
                    ["--query-decompose"]
                    if kind == "face" and grouping.face_method() == "face_query_decompose"
                    else []
                ),
                *(["--wespeaker"] if wespeaker else []),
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
                    await check()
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
    return output, wespeaker


@tracked
async def compare(
    db, user, source, kind, fragment, window_ms, query, *, offset=0, disconnected=None
):
    k, f, d = t.tracks.c, t.fragments.c, t.detections.c
    permitted_tracks = query.where(k.state == "estimated").subquery()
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
            within(t.turns, user),
            t.turns.c.overlap_group.is_(None),
            f.end_ms - f.start_ms >= (1000 if voice_method() == "eres2net" else 800),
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
    members = await db.execute(
        select(permitted_tracks).where(
            permitted_tracks.c.group_id.in_([item.group_id for item in inputs])
        )
    )
    evidence = await observations(db, user, kind, {r["id"]: r for r in members.mappings()})
    inputs, values = review_inputs(kind, inputs, evidence, fragment, window_ms)
    if fragment and not inputs:
        return {"items": [], "limited": False, "unusable": True}
    if len(inputs) < 2:
        return {
            "items": [],
            "clusters": [],
            "limited": limited,
            "next_offset": offset + size if fragment and limited else None,
            "compared": len(rows[:size]),
        }

    async def check():
        if disconnected and await disconnected():
            raise HTTPException(499)
        if not await permitted(db, user, source.id, kind):
            raise HTTPException(404)

    output, wespeaker = await infer(
        kind, backend.path(row.object_ref), "anchor" if fragment else "clusters", values, check
    )
    try:
        indices = json.loads(output)
        model = "WeSpeaker ResNet34-LM" if wespeaker else "3D-Speaker"
        if kind == "face":
            indices, _, model = grouping.face_report(indices, list(range(len(values))))
    except ValueError:
        emit("grouping.unavailable", logging.ERROR, stage=kind, reason="invalid")
        raise HTTPException(503) from None
    if not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    emit("grouping.complete", stage=kind, candidates=len(inputs), results=len(indices or []))
    if indices is None:
        return {"items": [], "limited": False, "unusable": True, "model": model}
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
            if item and item.group_id == inputs[i].group_id and item.group_id not in seen:
                seen.add(item.group_id)
                matches.append(dict(item._mapping, video_id=source.video_id, title=source.title))
        if fragment or len(matches) > 1:
            result.append(matches)
    return {
        "model": model,
        "items": result[0] if fragment else [],
        "clusters": [] if fragment else result,
        "limited": limited,
        "next_offset": offset + size if fragment and limited else None,
        "compared": len(rows[:size]),
    }
