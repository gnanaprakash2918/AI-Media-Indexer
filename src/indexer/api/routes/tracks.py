"""Source-local anonymous tracks, scoped separately from transcript search."""

import re
import unicodedata
from typing import Literal
from uuid import UUID, uuid4

from fastapi import Depends, Header, HTTPException, Request
from pydantic import Field
from sqlalchemy import Text, and_, cast, func, or_, select
from sqlalchemy.dialects.postgresql import distinct_on

from indexer.api.deps import latest_revision, library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.media import grouping
from indexer.policy.tracks import (
    STREAMS,
    Kind,
    approve_track,
    approved_purposes,
    installed,
    permitted,
    voice_method,
)
from indexer.search import explain
from indexer.search.cues import projected_text
from indexer.search.sources import snapshot
from indexer.search.track_ids import TrackRef, reference
from indexer.worker.scheduler import enqueue, event

from . import auto_groups, track_clusters, track_compare
from . import track_labels as labels

r = t.revisions.c
v = t.sources.c
k = t.tracks.c
f = t.fragments.c
j = t.jobs.c


class Approval(Contract):
    decision: Literal["reviewed_local_nonpersonal"]


def recordings(user, kind):
    return (
        select(r.id, v.id.label("video_id"), v.title, r.duration_ms)
        .join(t.sources, v.id == r.video_id)
        .where(
            within(t.sources, user),
            latest_revision(user),
            v.state == "published",
            r.id.in_(select(t.streams.c.revision_id).where(t.streams.c.kind == STREAMS[kind])),
            r.id.in_(
                select(t.uploads.c.revision_id).where(
                    within(t.uploads, user),
                    t.uploads.c.kind == "media",
                    t.uploads.c.principal_id == user["principal_id"],
                )
            ),
        )
        .order_by(v.created_at.desc(), v.id)
    )


@library.post("/videos/{video_id}/tracks/{kind}", status_code=202)
async def schedule_tracks(
    video_id: UUID,
    kind: Kind,
    body: Approval,
    idempotency_key: UUID = Header(),
    user=Depends(require("review")),
    db=Depends(transaction),
):
    row = (
        await db.execute(
            recordings(user, kind).where(v.id == video_id).with_for_update(of=t.revisions)
        )
    ).first()
    if not row or not await permitted(db, user, row.id):
        raise HTTPException(404)
    if not installed(kind):
        raise HTTPException(503)
    job = await db.scalar(
        select(j.id).where(
            within(t.jobs, user),
            j.revision_id == row.id,
            j.stage == kind,
            j.epoch == user["epoch"],
            j.state.in_(["ready", "running", "retry_wait", "paused"]),
        )
    )
    if job:
        return {"job_id": job}
    if not await permitted(db, user, row.id, kind):
        await approve_track(db, user, row.id, row.duration_ms, kind)
    return {"job_id": await enqueue(db, user, user["epoch"], kind, str(idempotency_key), row.id)}


def published(user, revision, kind):
    return published_tracks(user, kind).where(k.revision_id == revision)


def published_tracks(user, kind):
    return (
        select(k.id, k.label, k.state, k.kind)
        .join(t.jobs, j.id == k.session_id)
        .where(
            within(t.tracks, user),
            within(t.jobs, user),
            k.kind == kind,
            j.stage == kind,
            j.revision_id == k.revision_id,
            j.epoch == user["epoch"],
            j.state == "committed",
        )
    )


class Comparison(Approval):
    fragment_id: UUID | None = None
    window_ms: int | None = Field(default=None, ge=0, strict=True)
    offset: int = Field(default=0, ge=0, strict=True)


@library.post("/videos/{video_id}/tracks/{kind}/similar")
async def similar_tracks(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: Comparison,
    request: Request,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    source = (await db.execute(recordings(user, kind).where(v.id == video_id))).first()
    if not source or not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    return await track_compare.compare(
        db,
        user,
        source,
        kind,
        body.fragment_id,
        body.window_ms,
        published(user, source.id, kind).add_columns(labels.group_id(user)),
        offset=body.offset,
        disconnected=request.is_disconnected,
    )


@library.post("/videos/{video_id}/tracks/{kind}/auto-group")
async def auto_group_tracks(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: Approval,
    request: Request,
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    return await auto_groups.run(db, user, video_id, kind, request)


@library.post("/videos/{video_id}/tracks/{kind}/labels")
async def edit_tracks(
    video_id: UUID,
    kind: labels.Editable,
    body: labels.Edit,
    idempotency_key: UUID = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    row = (
        await db.execute(
            recordings(user, kind).where(v.id == video_id).with_for_update(of=t.revisions)
        )
    ).first()
    if not row or not await permitted(db, user, row.id, kind):
        raise HTTPException(404)
    if kind != "mask":
        await ensure_editable(db, user, row.id, kind)
    return await labels.apply(db, user, published(user, row.id, kind), kind, body, idempotency_key)


async def ensure_editable(db, user, revision, kind):
    # Rebuilding a channel replaces all its tracks. Require a fresh review afterwards.
    if await db.scalar(
        select(j.id)
        .where(
            within(t.jobs, user),
            j.revision_id == revision,
            j.stage.in_([kind, "reindex", "mask"]),
            j.state.in_(["running", "ready", "paused", "retry_wait"]),
        )
        .limit(1)
    ):
        raise HTTPException(409)


class PreviewChoice(Contract):
    track_id: UUID
    group_id: UUID
    fragment_id: UUID
    reset: bool = False


def preview_evidence(user, kind, query):
    query = query.join(t.fragments, f.track_id == k.id).where(
        within(t.fragments, user), k.state == "estimated"
    )
    if kind == "voice":
        return query.join(t.turns, t.turns.c.fragment_id == f.id).where(
            within(t.turns, user), t.turns.c.overlap_group.is_(None)
        )
    d = t.detections.c
    return query.join(t.detections, d.fragment_id == f.id).where(
        within(t.detections, user), d.status == "observed", d["class"] == "face"
    )


async def preview_choices(db, user, authorized):
    """Only resolve choices still bound to the same permitted track and group."""
    c = t.corrections.c
    group = c.patch["group"].astext
    query = (
        authorized.join(t.fragments, f.track_id == k.id)
        .join(t.corrections, c.target_ref == f.id)
        .where(
            within(t.fragments, user),
            within(t.corrections, user),
            k.state == "estimated",
            c.action == "track_preview",
            c.patch["track"].astext == cast(k.id, Text),
            group == labels.group_id(user),
        )
        .add_columns(f.id.label("clip"), c.reason_code)
        .ext(distinct_on(k.revision_id, group))
        .order_by(k.revision_id, group, c.created_at.desc(), c.new_revision.desc(), c.id)
    )
    return {row.id: row.clip for row in await db.execute(query) if row.reason_code == "chosen"}


@library.post("/videos/{video_id}/tracks/{kind}/preview", status_code=204)
async def choose_preview(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: PreviewChoice,
    idempotency_key: UUID = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    source = (
        await db.execute(
            recordings(user, kind).where(v.id == video_id).with_for_update(of=t.revisions)
        )
    ).first()
    if not source or not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    await ensure_editable(db, user, source.id, kind)
    authorized = published(user, source.id, kind)
    available = preview_evidence(user, kind, authorized).where(
        k.id == body.track_id, f.id == body.fragment_id, labels.group_id(user) == str(body.group_id)
    )
    if not await db.scalar(available.limit(1)):
        raise HTTPException(409)
    c = t.corrections.c
    key = f"preview/{user['library_id']}/{idempotency_key}"
    patch = {"group": str(body.group_id), "track": str(body.track_id)}
    reason = "reset" if body.reset else "chosen"
    prior = (
        await db.execute(
            select(c.target_ref, c.reason_code, c.patch).where(
                within(t.corrections, user),
                c.actor == user["principal_id"],
                c.idempotency_key == key,
            )
        )
    ).first()
    if prior:
        if (
            prior.target_ref != body.fragment_id
            or prior.reason_code != reason
            or prior.patch != patch
        ):
            raise HTTPException(409)
        return
    if (
        body.reset
        and (await preview_choices(db, user, authorized)).get(body.track_id) != body.fragment_id
    ):
        raise HTTPException(409)
    previous = (
        await db.scalar(
            select(func.max(c.new_revision)).where(
                within(t.corrections, user), c.target_ref == body.fragment_id
            )
        )
        or 0
    )
    await db.execute(
        t.corrections.insert().values(
            **scope(user),
            actor=user["principal_id"],
            target_ref=body.fragment_id,
            expected_revision=previous,
            new_revision=previous + 1,
            created_at=func.clock_timestamp(),
            action="track_preview",
            patch=patch,
            reason_code=reason,
            idempotency_key=key,
        )
    )
    await event(db, user, "track.corrected", body.track_id)


class Samples(Contract):
    ids: tuple[UUID, ...] = Field(min_length=1, max_length=24)


@library.post("/videos/{video_id}/tracks/{kind}/samples")
async def cluster_samples(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: Samples,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    """One measured appearance or isolated turn per visible card. No stored crops."""
    source = (await db.execute(recordings(user, kind).where(v.id == video_id))).first()
    if not source or not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    authorized = published(user, source.id, kind)
    covers = {
        key: value
        for key, value in (await preview_choices(db, user, authorized)).items()
        if key in body.ids
    }
    authorized = authorized.where(k.id.in_(body.ids))
    query = (
        preview_evidence(user, kind, authorized)
        .add_columns(f.start_ms, f.end_ms)
        .ext(distinct_on(k.id))
    )
    if covers:
        query = query.order_by(k.id, f.id.in_(list(covers.values())).desc())
    else:
        query = query.order_by(k.id)
    if kind == "voice":
        query = query.order_by((f.end_ms - f.start_ms).desc(), f.start_ms, f.id)
    else:
        d = t.detections.c
        query = query.add_columns(d.box, d.pts).order_by(d.score.desc(), d.pts, d.id)
    samples = {}
    for row in await db.execute(query):
        if kind == "face":
            n, den = row.box["tb"]
            samples[str(row.id)] = {"start_ms": row.pts * n * 1000 // den, "box": row.box["xyxy"]}
        else:
            samples[str(row.id)] = {"start_ms": row.start_ms, "end_ms": row.end_ms}
    return samples


@library.post("/videos/{video_id}/tracks/{kind}/clusters")
async def arrange_clusters(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: track_clusters.Arrange,
    idempotency_key: UUID = Header(),
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    source = (
        await db.execute(
            recordings(user, kind).where(v.id == video_id).with_for_update(of=t.revisions)
        )
    ).first()
    if not source or not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    await ensure_editable(db, user, source.id, kind)
    return await track_clusters.arrange(
        db, user, published(user, source.id, kind), kind, body, idempotency_key, source.id
    )


class RemoveMember(Contract):
    member: labels.Member
    fragment_id: UUID | None = None
    decision: Literal["remove_indexed_member"]


@library.post("/videos/{video_id}/tracks/{kind}/remove-member", status_code=204)
async def remove_member(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: RemoveMember,
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    from indexer.worker.stages.tracks import erase

    source = (
        await db.execute(
            recordings(user, kind).where(v.id == video_id).with_for_update(of=t.revisions)
        )
    ).first()
    if not source or not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    await ensure_editable(db, user, source.id, kind)
    authorized = published(user, source.id, kind)
    member = body.member
    track = (
        await db.execute(authorized.add_columns(labels.revision(user)).where(k.id == member.id))
    ).first()
    if not track or track.state != "estimated":
        raise HTTPException(404)
    if track.revision != member.revision:
        raise HTTPException(409)
    selected = track.id
    if body.fragment_id is not None:
        # Detach and remove in the same locked transaction. The remaining
        # turns keep their name and all existing group memberships.
        await track_clusters.arrange(
            db,
            user,
            authorized,
            kind,
            track_clusters.Arrange(
                action="detach",
                selection=(
                    track_clusters.Selection(
                        id=track.id, revision=track.revision, fragments=(body.fragment_id,)
                    ),
                ),
            ),
            uuid4(),
            source.id,
        )
        selected = (
            await db.execute(
                select(f.track_id).where(within(t.fragments, user), f.id == body.fragment_id)
            )
        ).scalar_one()
    await erase(db, user, source.id, kind, selected=[selected])
    await event(db, user, "track.group_removed", video_id)


class RemoveGroup(Contract):
    group_id: UUID
    members: tuple[labels.Member, ...] = Field(min_length=1, max_length=1000)
    decision: Literal["remove_indexed_group"]


def check_removal(body, rows):
    expected = {m.id: m.revision for m in body.members}
    if len(expected) != len(body.members):
        raise HTTPException(422)
    if not rows:
        raise HTTPException(404)
    if expected != {row.id: row.revision for row in rows}:
        raise HTTPException(409)
    return list(expected)


@library.post("/videos/{video_id}/tracks/{kind}/remove", status_code=204)
async def remove_group(
    video_id: UUID,
    kind: Literal["face", "voice"],
    body: RemoveGroup,
    user=Depends(require("edit")),
    db=Depends(transaction),
):
    from indexer.worker.stages.tracks import erase

    source = (
        await db.execute(
            recordings(user, kind).where(v.id == video_id).with_for_update(of=t.revisions)
        )
    ).first()
    if not source or not await permitted(db, user, source.id, kind):
        raise HTTPException(404)
    await ensure_editable(db, user, source.id, kind)
    rows = (
        await db.execute(
            published(user, source.id, kind)
            .add_columns(labels.revision(user))
            .where(labels.group_id(user) == str(body.group_id))
            .order_by(k.id)
            .with_for_update(of=t.tracks)
        )
    ).all()
    ids = check_removal(body, rows)
    await erase(db, user, source.id, kind, selected=ids)
    await event(db, user, "track.group_removed", video_id)


@library.get("/tracks/{kind}")
async def catalog(kind: Kind, user=Depends(require("review")), db=Depends(transaction)):
    from itertools import batched

    results = []
    for page in batched(await db.execute(recordings(user, kind)), 512):
        approved = await approved_purposes(db, user, [row.id for row in page])
        eligible = [key for key, purposes in approved.items() if kind in purposes]
        jobs = {}
        tracks: dict = {}
        if eligible:
            latest = await db.execute(
                select(j.id, j.state, j.revision_id)
                .where(
                    within(t.jobs, user),
                    j.revision_id.in_(eligible),
                    j.stage == kind,
                    j.epoch == user["epoch"],
                )
                .ext(distinct_on(j.revision_id))
                .order_by(j.revision_id, j.created_at.desc(), j.id)
            )
            jobs = {row.revision_id: {"id": row.id, "state": row.state} for row in latest}
            choices = (
                await preview_choices(
                    db, user, published_tracks(user, kind).where(k.revision_id.in_(eligible))
                )
                if kind in ("face", "voice")
                else {}
            )
            current = await db.execute(
                published_tracks(user, kind)
                .add_columns(
                    k.revision_id,
                    func.count(f.id).label("count"),
                    func.min(f.start_ms).label("first_ms"),
                    labels.original(user),
                    labels.revision(user),
                    labels.group_id(user),
                    (labels.latest(user, t.corrections.c.reason_code) == "automatic").label(
                        "automatic"
                    ),
                )
                .join(t.fragments, f.track_id == k.id)
                .where(within(t.fragments, user), k.revision_id.in_(eligible))
                .group_by(k.id)
                .order_by(k.revision_id, func.min(f.start_ms), k.id)
            )
            for item in current.mappings():
                entry = dict(item)
                if item.id in choices:
                    entry["preview_fragment"] = choices[item.id]
                tracks.setdefault(entry.pop("revision_id"), []).append(entry)
        for row in page:
            if row.id in approved:
                results.append(
                    {
                        "video_id": row.video_id,
                        "title": row.title,
                        "duration_ms": row.duration_ms,
                        "job": jobs.get(row.id),
                        "tracks": tracks.get(row.id, []),
                    }
                )
    can_group = kind in ("face", "voice") and grouping.available(kind)
    return {
        "available": installed(kind),
        "grouping_available": can_group,
        "grouping_method": (grouping.face_method() if kind == "face" else voice_method())
        if can_group
        else None,
        "items": results,
    }


def track_query(query):
    objects = re.fullmatch(
        r"(?:show\s+)?detected objects?(?:\s+with\s+(.{1,128}))?", query.strip(), re.IGNORECASE
    )
    if objects:
        return ("object", objects[1].strip('" ') if objects[1] else None, "")
    sound = re.fullmatch(
        r"(?:show\s+)?sounds?(?:\s+with\s+(.{1,128}))?", query.strip(), re.IGNORECASE
    )
    if sound:
        return ("sound", sound[1].strip('" ') if sound[1] else None, "")
    screen = re.fullmatch(
        r"(?:show\s+)?screen text(?:\s+with\s+(.{1,160}))?", query.strip(), re.IGNORECASE
    )
    if screen:
        if not screen[1]:
            return ("ocr", None, "")
        label = unicodedata.normalize("NFKC", screen[1].strip('" '))
        return ("ocr", label, "") if label else None
    named = re.fullmatch(
        r"(?:show\s+)?(objects?|masks?|faces?|voices?|speakers?)\s+named\s+(.{1,66})",
        query.strip(),
        re.IGNORECASE,
    )
    if named:
        label = named[2].strip('" ')
        name_kind = {"f": "face", "v": "voice", "s": "voice"}.get(named[1][0].lower(), "mask")
        return (name_kind, label, "") if 0 < len(label) <= 64 else None
    parsed = re.fullmatch(
        r"(?:show\s+)?(voices?|speakers?|faces?|scenes?|objects?|masks?)(?:\s+(\d{1,6}))?(?:\s+(saying|with)\s+(.{1,160}))?",
        query.strip(),
        re.IGNORECASE,
    )
    if not parsed:
        try:
            return reference(query)
        except ValueError:
            raise HTTPException(422, "Use a track number or full track or group ID") from None
    kind = (
        "mask"
        if parsed[1].lower().startswith(("object", "mask"))
        else next((k for k in ("face", "scene") if parsed[1].lower().startswith(k)), "voice")
    )
    if kind == "mask" and parsed[2]:
        return None
    if kind != "voice" and (parsed[3] or "").lower() == "saying":
        return None
    return kind, int(parsed[2]) if parsed[2] else None, (parsed[4] or "").strip('" ')


async def approved_tracks(db, user, statement, kind):
    for page in (await db.execute(statement)).partitions(128):
        approved = await approved_purposes(db, user, [row.id for row in page])
        for source in page:
            if kind in approved.get(source.id, ()):
                yield source


async def query_matches(db, user, kind, **options):
    """Resolve a bare track UUID through the same scoped lookups as a typed ID."""
    if kind != "track":
        return await matches(db, user, kind, **options)
    for channel in ("face", "voice"):
        page = await matches(db, user, channel, **options)
        if page["items"]:
            return page
    return {"items": [], "more": False}


async def matches(
    db,
    user,
    kind,
    *,
    video_ids=(),
    track_id=None,
    group_id=None,
    exact_name=False,
    event_terms=(),
    selector=None,
    words="",
    language=None,
    limit=24,
    offset=0,
    spans=None,
):
    generation = await snapshot(db, user)
    if not generation:
        return {"items": [], "more": False}
    sources = recordings(user, kind).where(
        r.id.in_(select(k.revision_id).where(within(t.tracks, user), k.kind == kind))
    )
    if video_ids:
        sources = sources.where(v.id.in_(video_ids))
    if isinstance(selector, TrackRef):
        key_match = (
            labels.group_id(user) == str(selector.value)
            if selector.group
            else k.id == selector.value
        )
        sources = sources.where(
            r.id.in_(select(k.revision_id).where(within(t.tracks, user), k.kind == kind, key_match))
        )
    if event_terms:
        terms_match = and_(func.lower(k.label).in_(event_terms), k.state != "uncertain")
        sources = sources.where(
            r.id.in_(
                select(k.revision_id).where(within(t.tracks, user), k.kind == kind, terms_match)
            )
        )
    if exact_name:
        sources = sources.where(
            r.id.in_(
                select(k.revision_id).where(
                    within(t.tracks, user),
                    k.kind == kind,
                    func.lower(k.label) == func.lower(selector),
                    k.state != "uncertain",
                )
            )
        )
    items: list[dict] = []
    async for source in approved_tracks(db, user, sources, kind):
        o = t.observations.c
        text = projected_text()
        cue = (
            select(text)
            .join(t.publications, t.publications.c.partition_id == o.partition_id)
            .where(
                within(t.observations, user),
                within(t.publications, user),
                t.publications.c.generation_id == generation,
                o.channel == "subtitle",
                o.revision_id == source.id,
                o.end_ms > f.start_ms,
                o.start_ms < f.end_ms,
            )
            .correlate(t.fragments)
        )
        if words:
            cue = cue.where(func.lower(text).contains(words.lower(), autoescape=True))
        if language:
            cue = cue.where(o.language == language)
        query = (
            published(user, source.id, kind)
            .join(t.fragments, f.track_id == k.id)
            .outerjoin(t.turns, t.turns.c.fragment_id == f.id)
            .add_columns(
                f.id.label("fragment_id"),
                labels.original(user),
                labels.group_id(user),
                f.start_ms,
                f.end_ms,
                f.method,
                f.confidence,
                select(t.detections.c.box)
                .where(within(t.detections, user), t.detections.c.fragment_id == f.id)
                .order_by(t.detections.c.pts)
                .limit(1)
                .correlate(t.fragments)
                .scalar_subquery()
                .label("box"),
                t.turns.c.overlap_group.is_not(None).label("overlap"),
                cue.order_by(o.start_ms, o.id).limit(1).scalar_subquery().label("excerpt"),
            )
            .where(within(t.fragments, user))
            .order_by(f.start_ms, f.id)
        )
        if spans is not None:
            query = query.where(
                or_(*(and_(f.start_ms < b, f.end_ms > a) for a, b in spans[source.video_id]))
            )
        if track_id:
            query = query.where(k.id == track_id)
        if group_id:
            query = query.where(labels.group_id(user) == str(group_id))
        if event_terms:
            query = query.where(terms_match)
        if isinstance(selector, TrackRef):
            query = query.where(key_match)
        elif exact_name:
            query = query.where(func.lower(k.label) == func.lower(selector), k.state != "uncertain")
        elif isinstance(selector, str):
            if kind in ("face", "voice"):
                query = query.where(k.state != "uncertain", k.label != labels.original(user))
            query = query.where(func.lower(k.label).contains(selector.lower(), autoescape=True))
        elif selector is not None:
            query = query.where(labels.original(user) == f"{kind.title()} {selector}")
        if (words or language) and kind not in ("ocr", "object", "sound"):
            query = query.where(cue.exists())
        if offset:
            count = await db.scalar(
                select(func.count()).select_from(query.order_by(None).subquery())
            )
            if count <= offset:
                offset -= count
                continue
        rows = await db.execute(query.offset(offset).limit(limit + 1 - len(items)))
        offset = 0
        for row in rows.mappings():
            if len(items) == limit:
                return {"items": items, "more": True}
            info = explain.direct(
                "overlap"
                if spans is not None
                else "screen"
                if kind == "ocr" and selector
                else "group_id"
                if isinstance(selector, TrackRef) and selector.group
                else "track_id"
                if isinstance(selector, TrackRef)
                else "number"
                if isinstance(selector, int) and kind in ("voice", "face")
                else "track",
                detector=row["confidence"],
                at=row["start_ms"],
                channel=kind,
            )
            items.append(dict(row, video_id=source.video_id, title=source.title, explanation=info))
    return {"items": items, "more": False}


async def overlap_clips(db, user, result, language, *, include_visual=True):
    # Join only cited subtitle intervals and the actual point of each suggested frame.
    # A surrounding preview window or an entire scene would create spurious links.
    spans: dict[UUID, list[tuple[int, int]]] = {}
    for hit in result["items"]:
        spans.setdefault(hit["video_id"], []).append((hit["start_ms"], hit["end_ms"]))
    # A visually similar frame cannot place a face or voice at an exact quote.
    visual = result.get("retrieval", {}).get("visual") if include_visual else None
    if visual:
        for hit in visual["items"]:
            ms = hit["start_ms"]
            spans.setdefault(hit["video_id"], []).append((ms, ms + 1))
    if not spans:
        return
    clips: list[dict] = []
    more = False
    for kind in ("face", "voice", "mask"):
        # A named clip can also be a time overlap. Keep three distinct examples per channel.
        named = {
            item["fragment_id"]
            for item in result.get("named_clips", {}).get("items", [])
            if item["kind"] == kind
        }
        page = await matches(
            db,
            user,
            kind,
            video_ids=list(spans),
            spans=spans,
            language=language,
            limit=3 + len(named),
        )
        rows = page["items"]
        if named:
            rows = [row for row in rows if row["fragment_id"] not in named]
        more = more or page["more"] or len(rows) > 3
        clips.extend(rows[:3])
    if clips:
        result["overlap_clips"] = {"items": clips, "more": more}
