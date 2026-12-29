"""Current, reviewed local index counts. Aggregate in PostgreSQL without reading media."""

from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy import and_, func, or_, select

from indexer.api.deps import latest_revision, library, require, transaction, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.policy.tracks import METHODS
from indexer.providers.local import image_space
from indexer.search.sources import snapshot


def approved(user, video):
    # Set-based equivalent of the whole-record review checks for local track reads.
    r, v, c, u = t.revisions.c, t.sources.c, t.reviews.c, t.uploads.c
    full = and_(c.epoch == user["epoch"], c.start_ms == 0, c.end_ms == r.duration_ms)
    purposes = (
        "process",
        "search",
        "playback",
        "face",
        "mask",
        "voice",
        "ocr",
        "object",
        "sound",
        "scene",
    )
    grants = {purpose: func.bool_and(full).filter(c.purpose == purpose) for purpose in purposes}
    rows = (
        select(r.id, *(check.label(name) for name, check in grants.items()))
        .join(t.sources, v.id == r.video_id)
        .join(t.reviews, c.revision_id == r.id)
        .where(
            latest_revision(user),
            within(t.sources, user),
            within(t.reviews, user),
            v.state == "published",
            r.id.in_(
                select(u.revision_id).where(
                    within(t.uploads, user),
                    u.kind == "media",
                    u.principal_id == user["principal_id"],
                )
            ),
            ~select(t.denials.c.id).where(within(t.denials, user)).exists(),
        )
        .group_by(r.id)
        .having(
            func.bool_and(and_(c.participant_id.is_(None), c.decision == "nonpersonal")),
            grants["process"],
            grants["search"],
            grants["playback"],
        )
    )
    if video:
        rows = rows.where(v.id == video)
    return rows.cte("allowed_recordings")


async def analysis_gaps(db, user, video_ids):
    """Only the local uploader can see unfinished work on approved recordings."""
    from .jobs import interrupted, recording_access

    if (
        not recording_access(user)
        or settings.profile != "fixture"
        or settings.object_backend != "local"
    ):
        return {}
    sources = approved(user, None)
    a, j = sources.c, t.jobs.c
    rank = func.row_number().over(
        partition_by=(j.revision_id, j.stage), order_by=(j.created_at.desc(), j.id)
    )
    jobs = (
        select(j.stage, j.state, interrupted().label("expired"), rank.label("run"))
        .select_from(sources)
        .join(t.jobs, j.revision_id == a.id)
        .where(
            within(t.jobs, user),
            j.epoch == user["epoch"],
            or_(*(and_(j.stage == kind, a[kind]) for kind in METHODS)),
        )
    )
    if video_ids:
        jobs = jobs.where(
            a.id.in_(
                select(t.revisions.c.id).where(
                    within(t.revisions, user), t.revisions.c.video_id.in_(video_ids)
                )
            )
        )
    latest = jobs.subquery().c
    rows = await db.execute(
        select(latest.stage, latest.state, latest.expired)
        .distinct()
        .where(latest.run == 1, latest.state != "committed")
    )
    gaps: dict[str, set[str]] = {}
    for kind, state, expired in rows:
        active = state in ("ready", "running", "retry_wait") and not expired
        gaps.setdefault("indexing" if active else "needs_attention", set()).add(kind)
    return {key: sorted(kinds) for key, kinds in gaps.items()}


@library.get("/stats")
async def stats(
    video_id: UUID | None = None, user=Depends(require("review")), db=Depends(transaction)
):
    if (
        settings.auth_mode != "local"
        or settings.object_backend != "local"
        or settings.profile != "fixture"
    ):
        raise HTTPException(404)
    generation = await snapshot(db, user)
    sources = approved(user, video_id)
    a = sources.c
    k, j, f, d = t.tracks.c, t.jobs.c, t.fragments.c, t.detections.c
    kinds = ("face", "voice", "scene", "ocr", "object", "sound", "mask")
    fragments = (
        select(f.id, k.kind, k.state)
        .select_from(sources)
        .join(t.tracks, k.revision_id == a.id)
        .join(t.jobs, j.id == k.session_id)
        .join(t.fragments, f.track_id == k.id)
        .where(
            within(t.tracks, user),
            within(t.jobs, user),
            within(t.fragments, user),
            j.stage == k.kind,
            j.revision_id == a.id,
            j.epoch == user["epoch"],
            j.state == "committed",
            or_(*(and_(k.kind == name, a[name]) for name in kinds)),
        )
        .cte("fragments_for_review")
    )
    h = fragments.c
    b, o, p = t.frame_batches.c, t.observations.c, t.publications.c
    # Keep the counts in one statement and one database snapshot.
    measures = [
        select(func.count(a.id)),
        select(func.coalesce(func.sum(func.jsonb_array_length(b.times_ms)), 0)).where(
            within(t.frame_batches, user), b.space == image_space(), b.revision_id.in_(select(a.id))
        ),
        select(func.count(o.id))
        .join(t.publications, p.partition_id == o.partition_id)
        .where(
            within(t.observations, user),
            within(t.publications, user),
            o.channel == "subtitle",
            p.generation_id == generation,
            o.revision_id.in_(select(a.id)),
        ),
        select(func.count(d.id))
        .join(fragments, h.id == d.fragment_id)
        .where(
            within(t.detections, user),
            d.status == "observed",
            d["class"] == "face",
            h.kind == "face",
            h.state == "estimated",
        ),
        *(select(func.count(h.id)).where(h.kind == name) for name in kinds),
    ]
    if not generation:
        return {key: 0 for key in ("recordings", "frames", "cues", "detections", *kinds)}
    values = (await db.execute(select(*(s.scalar_subquery() for s in measures)))).one()
    if video_id and not values[0]:
        raise HTTPException(404)
    return dict(zip(("recordings", "frames", "cues", "detections", *kinds), values, strict=True))
