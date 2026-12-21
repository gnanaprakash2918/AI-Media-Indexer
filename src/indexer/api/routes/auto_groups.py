"""Recompare whole automatic groups without resetting reviewed memberships."""

from collections import defaultdict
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
from .track_compare import _busy, observations


async def eligible(db, user, source, kind):
    from .tracks import published

    k, c = t.tracks.c, t.corrections.c
    query = (
        published(user, source.id, kind)
        .add_columns(
            k.session_id,
            labels.revision(user),
            labels.group_id(user),
            labels.latest(user, c.id).label("parent"),
            labels.latest(user, c.reason_code).label("reason"),
        )
        .order_by(k.id)
    )
    entries = (await db.execute(query)).mappings().all()
    protected = {
        item["group_id"]
        for item in entries
        if item["state"] != "estimated" or (item["revision"] and item["reason"] != "automatic")
    }
    return {item["id"]: item for item in entries if item["group_id"] not in protected}


def unchanged(before, after):
    return before.keys() == after.keys() and all(
        before[key]["parent"] == after[key]["parent"] for key in before
    )


def expand(tracks, groups):
    """Retain all original members and the manual editor's track limit."""
    members = defaultdict(list)
    for key, item in tracks.items():
        members[item["group_id"]].append(key)
    merged = []
    for group in groups:
        ids = [key for cluster in group for key in members[cluster]]
        if len(ids) <= 1000:
            merged.append(ids)
    return merged


async def snapshot(db, user, source, kind):
    tracks = await eligible(db, user, source, kind)
    return tracks, await observations(db, user, kind, tracks)


async def run(db, user, video_id: UUID, kind, request):
    from .tracks import ensure_editable, recordings

    async def source_for(conn, actor, *, lock=False):
        query = recordings(actor, kind).where(t.sources.c.id == video_id)
        if lock:
            query = query.with_for_update(of=t.revisions)
        source = (await conn.execute(query)).first()
        if not source or not await permitted(conn, actor, source.id, kind):
            raise HTTPException(404)
        await ensure_editable(conn, actor, source.id, kind)
        return source

    source = await source_for(db, user)
    tracks, rows = await snapshot(db, user, source, kind)
    if len({row["key"] for row in rows}) < 2:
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
        if actor != user or (await source_for(conn, actor, lock=action == "edit")).id != source.id:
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
        latest = await eligible(fresh, user, source, kind)
        # Any manual move, rename, detach or reindex invalidates the comparison.
        if not unchanged(tracks, latest):
            raise HTTPException(409)
        groups = expand(latest, groups)
        if groups:
            await grouping.persist(fresh, user, latest, groups)
            await event(fresh, user, "track.corrected", groups[0][0])
    return {"groups": len(groups), "members": sum(map(len, groups))}
