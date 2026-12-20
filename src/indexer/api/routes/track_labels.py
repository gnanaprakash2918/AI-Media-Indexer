"""Reviewed labels are projections over the original, source-scoped tracks."""

import re
import unicodedata
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import Field, model_validator
from sqlalchemy import Text, cast, func, select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.worker.scheduler import digest, event

Editable = Literal["face", "voice", "mask"]
k = t.tracks.c
c = t.corrections.c


class Member(Contract):
    id: UUID
    revision: int = Field(strict=True, ge=0)


class Edit(Contract):
    members: tuple[Member, ...] = Field(min_length=1, max_length=1000)
    label: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def validate_members(self):
        if len({m.id for m in self.members}) != len(self.members):
            raise ValueError("Duplicate track")
        if self.label is not None:
            value = unicodedata.normalize("NFC", self.label.strip())
            if not value or any(unicodedata.category(ch) == "Cc" for ch in value):
                raise ValueError("Invalid label")
        return self


def latest(user, field):
    return (
        select(field)
        .where(within(t.corrections, user), c.action == "label_track", c.target_ref == k.id)
        .order_by(c.new_revision.desc())
        .limit(1)
        .correlate(t.tracks)
        .scalar_subquery()
    )


def revision(user):
    return func.coalesce(latest(user, c.new_revision), 0).label("revision")


def group_id(user):
    return func.coalesce(latest(user, c.patch["group"].astext), cast(k.id, Text)).label("group_id")


def original(user):
    return func.coalesce(latest(user, c.patch["original"].astext), k.label).label("original")


async def apply(db, user, authorized, kind: Editable, body: Edit, key: UUID):
    ids = {m.id: m.revision for m in body.members}
    label = unicodedata.normalize("NFC", body.label.strip()) if body.label is not None else None
    if kind == "mask":
        if len(ids) != 1 or not label:
            raise HTTPException(422)
    elif label and re.fullmatch(r"(?:face|voice|speaker)\s*\d+|unassigned", label, re.IGNORECASE):
        raise HTTPException(422, "Choose a name different from the automatic labels")

    # The caller locks the source revision. Only a committed, current session can be edited.
    query = authorized.add_columns(
        revision(user), original(user), group_id(user), latest(user, c.id).label("parent")
    )
    rows = (
        await db.execute(query.where(k.id.in_(ids)).order_by(k.id).with_for_update(of=t.tracks))
    ).all()
    if len(rows) != len(ids) or any(row.state == "uncertain" for row in rows):
        raise HTTPException(404)
    signature = digest([kind, body.model_dump(mode="json")])
    request_key = f"track/{user['library_id']}/{key}"
    old = (
        await db.execute(
            select(c.patch).where(
                within(t.corrections, user),
                c.actor == user["principal_id"],
                c.idempotency_key == request_key,
            )
        )
    ).scalar_one_or_none()
    if old:
        if old.get("digest") != signature:
            raise HTTPException(409)
        return {"group_id": old["group"] if label else None}
    if any(ids[row.id] != row.revision for row in rows):
        raise HTTPException(409)
    groups = {row.group_id for row in rows}
    if label and kind != "mask":
        # Do not rename part of a group, or silently merge identical spellings.
        conflict = authorized.where(
            k.id.not_in(ids),
            (group_id(user).in_(groups)) | (func.lower(k.label) == func.lower(label)),
        )
        if (await db.execute(conflict.limit(1))).first():
            raise HTTPException(409)
    group = rows[0].group_id if len(groups) == 1 else str(uuid4())
    occupied = set()
    if not label:
        # A cluster may retain the original destination track's ID after a merge.
        occupied = set(
            (
                await db.execute(
                    select(group_id(user))
                    .select_from(t.tracks)
                    .where(
                        within(t.tracks, user),
                        k.id.not_in(ids),
                        group_id(user).in_([str(id) for id in ids]),
                    )
                )
            ).scalars()
        )
    for index, row in enumerate(rows):
        value = label or row.original
        await db.execute(
            t.corrections.insert().values(
                **scope(user),
                target_ref=row.id,
                actor=user["principal_id"],
                expected_revision=row.revision,
                new_revision=row.revision + 1,
                supersedes=row.parent,
                action="label_track",
                reason_code="reviewed" if label else "detach",
                idempotency_key=request_key if not index else f"{request_key}/{index}",
                patch={
                    "digest": signature,
                    "original": row.original,
                    "label": value,
                    "group": group
                    if label
                    else (str(uuid4()) if str(row.id) in occupied else str(row.id)),
                },
            )
        )
    if label:
        await db.execute(
            t.tracks.update().where(within(t.tracks, user), k.id.in_(ids)).values(label=label)
        )
    else:
        for row in rows:
            await db.execute(
                t.tracks.update()
                .where(within(t.tracks, user), k.id == row.id)
                .values(label=row.original)
            )
    await event(db, user, "track.corrected", rows[0].id)
    return {"group_id": group if label else None}
