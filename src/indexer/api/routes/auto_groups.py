"""Group untouched tracks from earlier indexes without resetting reviewed memberships."""

from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.deps import current, require, within
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.media import grouping
from indexer.policy.tracks import permitted
from indexer.storage import store
from indexer.storage.local import Local
from indexer.worker.scheduler import event

from . import track_labels as labels
from .track_compare import _busy


async def snapshot(db, user, source, kind):
    from .tracks import published

    k, f, d, u = t.tracks.c, t.fragments.c, t.detections.c, t.turns.c
    query = (
        published(user, source.id, kind)
        .join(t.fragments, f.track_id == k.id)
        .where(within(t.fragments, user), k.state == "estimated", labels.revision(user) == 0)
        .add_columns(k.session_id, f.id.label("fragment"), f.start_ms, f.end_ms)
    )
    if kind == "face":
        query = (
            query.join(t.detections, d.fragment_id == f.id)
            .where(within(t.detections, user), d.status == "observed", d["class"] == "face")
            .add_columns(d.pts, d.box, d.score)
            .distinct(f.id)
            .order_by(f.id, d.score.desc(), d.pts)
        )
    else:
        query = (
            query.join(t.turns, u.fragment_id == f.id)
            .where(within(t.turns, user))
            .add_columns(u.overlap_group)
            .order_by(f.start_ms, f.id)
        )
    tracks, rows = {}, []
    for item in (await db.execute(query)).mappings():
        tracks[item["id"]] = item
        rows.append(
            {
                "key": item["id"],
                "start_ms": item["start_ms"],
                "end_ms": item["end_ms"],
                "uncertain": False,
                "overlap": item.get("overlap_group") is not None,
                "detections": [item] if kind == "face" else [],
            }
        )
    return tracks, rows


async def run(db, user, video_id: UUID, kind, request):
    from .tracks import ensure_editable, recordings

    async def source_for(conn, actor):
        source = (
            await conn.execute(recordings(actor, kind).where(t.sources.c.id == video_id))
        ).first()
        if not source or not await permitted(conn, actor, source.id, kind):
            raise HTTPException(404)
        await ensure_editable(conn, actor, source.id, kind)
        return source

    source = await source_for(db, user)
    tracks, rows = await snapshot(db, user, source, kind)
    if len(tracks) < 2:
        return {"groups": 0, "members": 0}
    asset = (
        await db.execute(
            select(t.renditions).where(
                within(t.renditions, user), t.renditions.c.revision_id == source.id
            )
        )
    ).one()
    backend = store()
    if not isinstance(backend, Local):
        raise HTTPException(404)
    # Release library locks during model inference and reauthorize before returning or writing.
    await db.commit()

    async def authorize(conn, action):
        session = await current(request, conn)
        actor = await require(action)(library_id=user["library_id"], db=conn, session=session)
        if actor != user or (await source_for(conn, actor)).id != source.id:
            raise HTTPException(409)
        if backend.stat(asset.object_ref) != (asset.size, asset.version):
            raise HTTPException(409)

    async def check():
        if await request.is_disconnected():
            raise HTTPException(499)
        async with engine.begin() as conn:
            await authorize(conn, "review")

    if _busy.locked():
        raise HTTPException(429)
    async with _busy:
        try:
            groups = await grouping.compare(kind, backend.path(asset.object_ref), rows, check)
        except grouping.ComparisonUnavailable:
            grouping.unavailable(kind)
            raise HTTPException(503) from None

    async with engine.begin() as fresh:
        await authorize(fresh, "edit")
        latest, _ = await snapshot(fresh, user, source, kind)
        # Any manual move, rename, detach or reindex invalidates the comparison.
        if latest.keys() != tracks.keys():
            raise HTTPException(409)
        if groups:
            await grouping.persist(fresh, user, latest, groups)
            await event(fresh, user, "track.corrected", groups[0][0])
    return {"groups": len(groups), "members": sum(map(len, groups))}
