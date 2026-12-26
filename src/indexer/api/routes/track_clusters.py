"""Move original tracks or selected clips without deleting indexed evidence."""

import re
import unicodedata
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import Field, field_validator, model_validator
from sqlalchemy import case, select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.telemetry import tracked
from indexer.worker.scheduler import digest, event

from . import track_labels as labels

k, f, c = t.tracks.c, t.fragments.c, t.corrections.c


class Selection(labels.Member):
    exclude: bool = Field(default=False, strict=True)
    fragments: tuple[UUID, ...] | None = Field(default=None, min_length=1, max_length=1000)


class Arrange(Contract):
    action: Literal["create", "move", "detach"]
    selection: tuple[Selection, ...] = Field(min_length=1, max_length=1000)
    destination: UUID | None = None
    target: tuple[labels.Member, ...] = Field(default=(), max_length=1000)
    label: str | None = Field(default=None, max_length=64)

    @field_validator("label")
    @classmethod
    def clean_label(cls, value):
        if value is None:
            return None
        name = unicodedata.normalize("NFC", value.strip())
        if (
            not name
            or any(unicodedata.category(ch) == "Cc" for ch in name)
            or re.fullmatch(r"(face|voice|speaker)\s*\d+|unassigned", name, re.IGNORECASE)
        ):
            raise ValueError("Choose a different cluster name")
        return name

    @model_validator(mode="after")
    def validate_edit(self):
        ids = [m.id for m in (*self.selection, *self.target)]
        clips = [fid for m in self.selection for fid in m.fragments or ()]
        if len(ids) != len(set(ids)) or len(clips) != len(set(clips)) or len(clips) > 1000:
            raise ValueError("Select each track and clip once")
        if any(m.exclude and not m.fragments for m in self.selection):
            raise ValueError("Missing excluded clips")
        if self.action == "move":
            if not self.destination or not self.target:
                raise ValueError("Choose a destination")
        elif self.destination or self.target:
            raise ValueError("Unexpected destination")
        if self.label is not None and self.action != "create":
            raise ValueError("Only new clusters accept a name")
        return self


def validate_selection(body, tracks, clips):
    by_id = {row.id: row for row in tracks}
    for member in (*body.selection, *body.target):
        row = by_id.get(member.id)
        if row is None or row.state != "estimated":
            raise HTTPException(404)
        if member.revision != row.revision:
            raise HTTPException(409)
    if body.destination:
        actual = {row.id for row in tracks if row.group_id == str(body.destination)}
        if actual != {m.id for m in body.target}:
            raise HTTPException(409)
    total = 0
    for m in body.selection:
        if m.fragments and not set(m.fragments) <= clips.get(m.id, set()):
            raise HTTPException(409)
        if m.fragments:
            n = len(clips[m.id]) - len(m.fragments) if m.exclude else len(m.fragments)
            total += n
            if n == 0 or total > 1000:
                raise HTTPException(422, "Select between 1 and 1,000 clips")


def selection_parts(member, fragments, detach):
    """Return whether the original track moves, plus splits to make first."""
    if not member.fragments:
        return True, []
    chosen = (
        tuple(sorted(fragments.difference(member.fragments)))
        if member.exclude
        else member.fragments
    )
    full = len(chosen) == len(fragments)
    if detach:
        return full, [(fid,) for fid in chosen[int(full) :]]
    return (True, []) if full else (False, [chosen])


def default_label(kind, tracks):
    used = {row.label.casefold() for row in tracks}
    number = 1
    while f"{kind} cluster {number}" in used:
        number += 1
    return f"{kind.title()} cluster {number}"


@tracked
async def arrange(db, user, authorized, kind, body, key, revision):
    # The caller holds the source revision lock. Keep all updates in this transaction.
    signature = digest([str(revision), kind, body.model_dump(mode="json")])
    request_key = f"cluster/{user['library_id']}/{key}"
    previous = await db.scalar(
        select(c.patch).where(
            within(t.corrections, user),
            c.actor == user["principal_id"],
            c.idempotency_key == request_key,
        )
    )
    if previous:
        if previous.get("digest") != signature:
            raise HTTPException(409)
        return previous["result"]

    tracks = (
        await db.execute(
            authorized.add_columns(
                labels.revision(user),
                labels.original(user),
                labels.group_id(user),
                labels.latest(user, c.id).label("parent"),
                k.revision_id,
                k.session_id,
            ).order_by(k.id)
        )
    ).all()
    by_id = {row.id: row for row in tracks}
    partial = [m.id for m in body.selection if m.fragments and m.id in by_id]
    clips: dict = {}
    if partial:
        for old, fid in await db.execute(
            select(f.track_id, f.id)
            .where(within(t.fragments, user), f.track_id.in_(partial))
            .with_for_update()
        ):
            clips.setdefault(old, set()).add(fid)
    validate_selection(body, tracks, clips)
    detach = body.action == "detach"
    destination = str(body.destination or uuid4()) if not detach else None
    label = body.label
    if body.target:
        target = by_id[body.target[0].id]
        if target.label != target.original:
            label = target.label
    if body.label and any(row.label.casefold() == body.label.casefold() for row in tracks):
        raise HTTPException(409, "Choose the existing cluster to merge into it")
    if not detach and not label:
        label = default_label(kind, tracks)

    number = max(
        (
            int(m[1])
            for row in tracks
            if (m := re.fullmatch(rf"{kind.title()} (\d+)", row.original))
        ),
        default=0,
    )
    # A group that started as a single track may share its UUID. Once merged,
    # detaching that member must never claim the remaining cluster's UUID.
    occupied = {row.group_id for row in tracks}
    result = {"group_id": destination, "label": label}
    changes: list[dict] = []
    updates = {}
    births = []
    moves = {}

    def record(track, original, revision, parent, value, group, reason):
        updates[track] = value
        index = len(changes)
        changes.append(
            dict(
                **scope(user),
                target_ref=track,
                actor=user["principal_id"],
                expected_revision=revision,
                new_revision=revision + 1,
                supersedes=parent,
                action="label_track",
                reason_code=reason,
                idempotency_key=request_key if not index else f"{request_key}/{index}",
                patch={
                    "digest": signature,
                    "original": original,
                    "label": value,
                    "group": group,
                    **({"result": result} if not index else {}),
                },
            )
        )

    for member in body.selection:
        source = by_id[member.id]
        whole, splits = selection_parts(member, clips.get(source.id, set()), detach)
        # Keeping the unselected clips in place still invalidates stale selections.
        current = source.group_id
        if whole:
            current = destination or (
                str(uuid4()) if str(source.id) in occupied else str(source.id)
            )
        record(
            source.id,
            source.original,
            source.revision,
            source.parent,
            (label or source.original) if whole else source.label,
            current,
            "detach" if detach else "reviewed",
        )
        for subset in splits:
            number += 1
            new_id = uuid4()
            original = f"{kind.title()} {number}"
            births.append(
                dict(
                    **scope(user),
                    id=new_id,
                    revision_id=source.revision_id,
                    kind=kind,
                    session_id=source.session_id,
                    birth_key=f"split/{new_id}",
                    label=label or original,
                    state="estimated",
                )
            )
            moves.update(dict.fromkeys(subset, new_id))
            record(
                new_id,
                original,
                0,
                None,
                label or original,
                destination or str(new_id),
                "detach" if detach else "reviewed",
            )
    for member in body.target:
        row = by_id[member.id]
        record(row.id, row.original, row.revision, row.parent, label, destination, "reviewed")
    if births:
        await db.execute(t.tracks.insert(), births)
        await db.execute(
            t.fragments.update()
            .where(within(t.fragments, user), f.id.in_(moves))
            .values(track_id=case(moves, value=f.id, else_=f.track_id))
        )
    await db.execute(t.corrections.insert(), changes)
    await db.execute(
        t.tracks.update()
        .where(within(t.tracks, user), k.id.in_(updates))
        .values(label=case(updates, value=k.id, else_=k.label))
    )
    await event(db, user, "track.corrected", body.selection[0].id)
    return result
