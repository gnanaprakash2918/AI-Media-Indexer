"""Review similar groups in other recordings without enrolling an identity."""

import json
import re
from typing import Literal
from uuid import UUID, uuid5

from fastapi import Depends, Header, HTTPException, Request
from pydantic import Field, model_validator
from sqlalchemy import select

from indexer.api.deps import current, library, request_engine, require, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media import grouping
from indexer.policy.tracks import approved_purposes
from indexer.search.track_queries import published, published_tracks, recordings
from indexer.storage import store
from indexer.storage.local import Local
from indexer.worker.scheduler import digest

from . import track_compare
from . import track_labels as labels
from .tracks import Approval, ensure_editable

Kind = Literal["face", "voice"]


class NameGroup(Contract):
    video_id: UUID
    group_id: UUID
    members: tuple[labels.Member, ...] = Field(min_length=1, max_length=1000)


class NameReview(Approval):
    groups: tuple[NameGroup, ...] = Field(min_length=2, max_length=65)

    @model_validator(mode="after")
    def independent(self):
        if any(g.video_id == self.groups[0].video_id for g in self.groups[1:]):
            raise ValueError("Choose other recordings")
        if len({g.group_id for g in self.groups}) != len(self.groups):
            raise ValueError("Duplicate group")
        members = [m.id for g in self.groups for m in g.members]
        if len(set(members)) != len(members) or len(members) > 5000:
            raise ValueError("Invalid selection")
        return self


class NameConfirmation(NameReview):
    label: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def unique(self):
        if len({g.video_id for g in self.groups}) != len(self.groups):
            raise ValueError("Choose one group per recording")
        labels.Edit(members=self.groups[0].members, label=self.label)
        return self


async def sources(db, user, kind, body, *, lock=False):
    videos = {g.video_id for g in body.groups}
    query = recordings(user, kind).where(t.sources.c.id.in_(videos))
    if lock:
        query = query.with_for_update(of=t.revisions)
    revisions = {row.video_id: row.id for row in await db.execute(query)}
    approved = await approved_purposes(db, user, list(revisions.values()))
    if revisions.keys() != videos or any(
        kind not in approved.get(r, ()) for r in revisions.values()
    ):
        raise HTTPException(404)
    return revisions


async def checked_tracks(db, user, kind, body, revisions):
    k = t.tracks.c
    query = (
        published_tracks(user, kind)
        .add_columns(
            k.revision_id, labels.group_id(user), labels.revision(user), labels.original(user)
        )
        .where(
            k.revision_id.in_(revisions.values()),
            labels.group_id(user).in_([str(g.group_id) for g in body.groups]),
        )
    )
    rows = {row.id: row for row in (await db.execute(query)).mappings()}
    if len(rows) != sum(len(g.members) for g in body.groups):
        raise HTTPException(409)
    for i, group in enumerate(body.groups):
        for member in group.members:
            row = rows.get(member.id)
            if (
                row is None
                or row.revision_id != revisions[group.video_id]
                or row.group_id != str(group.group_id)
                or row.revision != member.revision
                or row.state != "estimated"
            ):
                raise HTTPException(409)
            if (
                i
                and row.label != row.original
                and not re.fullmatch(r"(face|voice) cluster \d+", row.label, re.IGNORECASE)
            ):
                raise HTTPException(409)
    return rows


async def samples(db, user, kind, body, backend):
    revisions = await sources(db, user, kind, body)
    rows = await checked_tracks(db, user, kind, body, revisions)
    evidence = await track_compare.observations(db, user, kind, rows)
    keys, values = grouping.samples(kind, evidence)
    by_group = dict(zip(keys, values, strict=True))
    paths = {}
    for asset in await db.execute(
        select(t.renditions).where(
            within(t.renditions, user), t.renditions.c.revision_id.in_(revisions.values())
        )
    ):
        try:
            if backend.stat(asset.object_ref) != (asset.size, asset.version):
                raise HTTPException(409)
        except OSError:
            raise HTTPException(409) from None
        paths[asset.revision_id] = str(backend.path(asset.object_ref))
    if set(paths) != set(revisions.values()):
        raise HTTPException(409)
    inputs = []
    for group in body.groups:
        sample = by_group.get(str(group.group_id))
        if sample is not None:
            # Bound long speaker histories while keeping the longest isolated turns.
            if kind == "voice":
                sample["spans"] = sorted(sample["spans"], key=lambda s: s[0] - s[1])[:3]
            sample["path"] = paths[revisions[group.video_id]]
        inputs.append(sample)
    return inputs


@library.post("/tracks/{kind}/name-matches")
async def name_matches(
    kind: Kind,
    body: NameReview,
    request: Request,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    backend = store()
    if not isinstance(backend, Local):
        raise HTTPException(404)
    if not grouping.available(kind):
        raise HTTPException(503)
    inputs = await samples(db, user, kind, body, backend)
    valid = [i for i, sample in enumerate(inputs) if sample is not None]
    if not inputs[0] or len(valid) < 2:
        return {"items": [], "unusable": not inputs[0]}
    # Do not retain the library lock during model inference.
    await db.commit()

    async def authorize(conn):
        actor = await require("review")(user["library_id"], conn, await current(request, conn))
        if actor != user:
            raise HTTPException(409)

    async def check():
        if await request.is_disconnected():
            raise HTTPException(499)
        async with request_engine(request).begin() as conn:
            await authorize(conn)
            await sources(conn, user, kind, body)

    output, _ = await track_compare.infer(
        kind, "-", "other-recordings", [inputs[i] for i in valid], check
    )
    async with request_engine(request).begin() as conn:
        await authorize(conn)
        if inputs != await samples(conn, user, kind, body, backend):
            raise HTTPException(409)
    try:
        indices = json.loads(output)
    except ValueError:
        raise HTTPException(503) from None
    if indices is None:
        return {"items": [], "unusable": True}
    if (
        not isinstance(indices, list)
        or any(type(i) is not int or not 0 < i < len(valid) for i in indices)
        or len(indices) != len(set(indices))
    ):
        raise HTTPException(503)

    def preview(index):
        sample = inputs[index]
        at = sample["start_ms"]
        start, end = next((a, b) for a, b in sample["spans"] if a <= at < b)
        return {
            "index": index,
            "start_ms": start,
            "end_ms": end,
            "at": at,
            "box": sample["box"]["xyxy"] if kind == "face" else None,
        }

    return {"anchor": preview(0), "items": [preview(valid[i]) for i in indices]}


@library.post("/tracks/{kind}/confirm-name", status_code=204)
async def confirm_name(
    kind: Kind,
    body: NameConfirmation,
    idempotency_key: UUID = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    revisions = await sources(db, user, kind, body, lock=True)
    signature = digest(["confirm-name", kind, body.model_dump(mode="json")])
    c = t.corrections.c
    previous = await db.scalar(
        select(c.patch).where(
            within(t.corrections, user),
            c.actor == user["principal_id"],
            c.idempotency_key == f"track/{user['library_id']}/{idempotency_key}",
        )
    )
    if previous:
        if previous.get("digest") != signature:
            raise HTTPException(409)
        return
    await checked_tracks(db, user, kind, body, revisions)
    # One transaction, separate local group IDs and correction history for every source.
    for i, group in enumerate(body.groups):
        revision = revisions[group.video_id]
        await ensure_editable(db, user, revision, kind)
        key = uuid5(idempotency_key, str(group.video_id)) if i else idempotency_key
        await labels.apply(
            db,
            user,
            published(user, revision, kind),
            kind,
            labels.Edit(members=group.members, label=body.label),
            key,
            request_digest=signature,
        )
