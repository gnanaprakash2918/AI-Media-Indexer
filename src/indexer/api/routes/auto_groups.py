"""Revisit unreviewed face tracks and voice groups without resetting manual edits."""

from collections import defaultdict
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.deps import current, require, within
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.media import grouping
from indexer.policy.tracks import permitted
from indexer.search.track_queries import published, recordings
from indexer.storage import store
from indexer.storage.local import Local
from indexer.worker.scheduler import event

from . import track_labels as labels
from .track_compare import _busy, observations


async def eligible(db, user, source, kind):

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
    # Start faces from their original tracks. An old, incorrect group must
    # not collapse unrelated faces into a single vector before comparison.
    inputs = {key: {"group_id": key} for key in tracks} if kind == "face" else tracks
    rows = await observations(db, user, kind, inputs)
    if kind == "face" and grouping.face_method() == "face_query_decompose":
        # Keep the comparison recording-local. No saved IDs or names leave the API.
        previous: dict[str, int] = {}
        for row in rows:
            group = tracks[row["key"]]["group_id"]
            row["prior"] = previous.setdefault(group, len(previous))
    return tracks, rows


def face_changes(tracks, groups, usable):
    """Only revise complete, changed memberships. Preserve stable group IDs."""
    previous = defaultdict(set)
    for key, row in tracks.items():
        previous[row["group_id"]].add(key)
    frozen = {key for members in previous.values() if not members <= usable for key in members}
    # If a proposed group touches protected evidence, withhold that entire
    # connected component. Other components remain independent.
    linked = {key: group for group in groups for key in group}
    pending = list(frozen)
    while pending:
        key = pending.pop()
        for peer in linked.pop(key, ()):
            if peer not in frozen:
                old = previous[tracks[peer]["group_id"]]
                frozen.update(old)
                pending.extend(old)
    changed = [
        group
        for group in groups
        if group[0] not in frozen and set(group) != previous[tracks[group[0]]["group_id"]]
    ]
    changed.extend(
        [key]
        for key, row in tracks.items()
        if key not in frozen and key not in linked and len(previous[row["group_id"]]) > 1
    )
    return changed


async def run(db, user, video_id: UUID, kind, request):
    from .tracks import ensure_editable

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
    ).one_or_none()
    if asset is None:
        raise HTTPException(409, headers={"X-Grouping-Issue": "playback"})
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
        try:
            current_version = backend.stat(asset.object_ref)
        except OSError:
            raise HTTPException(409, headers={"X-Grouping-Issue": "playback"}) from None
        if current_version != (asset.size, asset.version):
            raise HTTPException(409, headers={"X-Grouping-Issue": "playback"})

    async def check():
        if await request.is_disconnected():
            raise HTTPException(499)
        async with engine.begin() as conn:
            await authorize(conn, "review")

    if _busy.locked():
        raise HTTPException(429)
    report: dict | None = {} if kind == "face" else None
    async with _busy:
        try:
            groups = await grouping.compare(
                kind, backend.path(asset.object_ref), rows, check, report=report
            )
        except grouping.ComparisonUnavailable as exc:
            grouping.unavailable(kind, exc)
            status = 504 if exc.reason == "timeout" else 503
            raise HTTPException(status, headers={"X-Grouping-Issue": exc.reason}) from None

    async with engine.begin() as fresh:
        await authorize(fresh, "edit")
        latest = await eligible(fresh, user, source, kind)
        # Any manual move, rename, detach or reindex invalidates the comparison.
        if not unchanged(tracks, latest):
            raise HTTPException(409)
        if report is not None:
            groups = face_changes(latest, groups, report.get("usable", set()))
        else:
            groups = expand(latest, groups)
        if groups:
            await grouping.persist(fresh, user, latest, groups)
            await event(fresh, user, "track.corrected", groups[0][0])
    separated = sum(len(group) == 1 for group in groups)
    response = {"groups": len(groups) - separated, "members": sum(map(len, groups)) - separated}
    if report:
        response.update(
            model=report["model"],
            separated=separated,
            compared=report["compared"],
            primary=report["primary"],
        )
    return response
