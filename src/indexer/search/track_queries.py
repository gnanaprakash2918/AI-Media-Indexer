"""Authorized batch queries shared by track results and ordered evidence."""

from contextlib import aclosing

from sqlalchemy import and_, func, or_, select

from indexer.db import tables as t
from indexer.db.scope import latest_revision, within
from indexer.policy.tracks import STREAMS, approved_purposes
from indexer.search import explain
from indexer.search import track_labels as labels
from indexer.search.cues import projected_text
from indexer.search.sequence import Event
from indexer.search.sources import snapshot
from indexer.search.track_ids import TrackRef

r = t.revisions.c
v = t.sources.c
k = t.tracks.c
f = t.fragments.c
j = t.jobs.c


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


def selector_conditions(user, kind, selector, exact_name):
    if isinstance(selector, TrackRef):
        return [
            labels.group_id(user) == str(selector.value)
            if selector.group
            else k.id == selector.value
        ]
    if exact_name:
        return [func.lower(k.label) == func.lower(selector), k.state != "uncertain"]
    if isinstance(selector, str):
        conditions = [func.lower(k.label).contains(selector.lower(), autoescape=True)]
        if kind in ("face", "voice"):
            conditions.extend([k.state != "uncertain", k.label != labels.original(user)])
        return conditions
    if selector is not None:
        return [labels.original(user) == f"{kind.title()} {selector}"]
    return []


async def approved_pages(db, user, statement, kind):
    async with db.stream(statement.execution_options(yield_per=128)) as stream:
        async for page in stream.partitions(128):
            approved = await approved_purposes(db, user, [row.id for row in page])
            allowed = [row for row in page if kind in approved.get(row.id, ())]
            if allowed:
                yield allowed


def fragments(user, kind, criteria):
    return (
        published_tracks(user, kind)
        .join(t.fragments, f.track_id == k.id)
        .where(within(t.fragments, user), *criteria)
    )


async def sequence_events(db, user, steps, events):
    """Keep the first 1,000 per step and revision, plus one to detect truncation."""
    approved = await approved_purposes(db, user, list(events))
    partial = False
    owned_by_kind = {}
    for i, step in steps:
        kind = step.channel
        if kind not in owned_by_kind:
            eligible = [rev for rev, purposes in approved.items() if kind in purposes]
            if not eligible:
                continue
            # Keep the bounded ownership check separate. A nested semi-join here can
            # rescan the entire catalog for every track immediately after an import.
            statement = (
                recordings(user, kind)
                .with_only_columns(r.id)
                .where(r.id.in_(eligible))
                .order_by(None)
            )
            owned_by_kind[kind] = (await db.scalars(statement)).all()
        owned = owned_by_kind[kind]
        if not owned:
            continue
        selector = step.selector
        exact = kind in ("voice", "face") and isinstance(selector, str)
        numbered = (
            fragments(user, kind, selector_conditions(user, kind, selector, exact))
            .where(k.revision_id.in_(owned))
            .with_only_columns(
                k.revision_id,
                k.label,
                f.start_ms,
                f.end_ms,
                func.row_number()
                .over(partition_by=k.revision_id, order_by=(f.start_ms, f.id))
                .label("position"),
                maintain_column_froms=True,
            )
            .subquery()
        )
        query = (
            select(numbered)
            .where(numbered.c.position <= 1001)
            .order_by(numbered.c.revision_id, numbered.c.position)
        )
        async with db.stream(query.execution_options(yield_per=512)) as stream:
            async for row in stream:
                if row.position > 1000:
                    partial = True
                    continue
                rev = row.revision_id
                events[rev][i].append(Event(row.start_ms, row.end_ms, 1, str(rev), row.label))
    return partial


def fragment_query(user, generation, kind, criteria, page, words, language, spans):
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
            o.revision_id == k.revision_id,
            o.end_ms > f.start_ms,
            o.start_ms < f.end_ms,
        )
        .correlate(t.fragments, t.tracks)
    )
    if words:
        cue = cue.where(func.lower(text).contains(words.lower(), autoescape=True))
    if language:
        cue = cue.where(o.language == language)
    query = (
        fragments(user, kind, criteria)
        .join(t.revisions, r.id == k.revision_id)
        .join(t.sources, v.id == r.video_id)
        .outerjoin(t.turns, t.turns.c.fragment_id == f.id)
        .add_columns(
            v.id.label("video_id"),
            v.title,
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
        .where(
            within(t.revisions, user),
            within(t.sources, user),
            k.revision_id.in_([row.id for row in page]),
        )
        .order_by(v.created_at.desc(), v.id, f.start_ms, f.id)
    )
    if spans is not None:
        # Times from one recording never constrain fragments from a different recording.
        intervals = [
            and_(k.revision_id == row.id, f.start_ms < b, f.end_ms > a)
            for row in page
            for a, b in spans.get(row.video_id, ())
        ]
        query = query.where(or_(*intervals) if intervals else False)
    if (words or language) and kind not in ("ocr", "object", "sound"):
        query = query.where(cue.exists())
    return query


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

    criteria = selector_conditions(user, kind, selector, exact_name)
    if track_id:
        criteria.append(k.id == track_id)
    if group_id:
        criteria.append(labels.group_id(user) == str(group_id))
    if event_terms:
        criteria.extend([func.lower(k.label).in_(event_terms), k.state != "uncertain"])
        if kind in ("face", "voice"):
            criteria.append(k.label != labels.original(user))
    matching = select(k.revision_id).where(within(t.tracks, user), k.kind == kind, *criteria)
    sources = recordings(user, kind).where(r.id.in_(matching))
    if video_ids:
        sources = sources.where(v.id.in_(video_ids))
    items: list[dict] = []
    async with aclosing(approved_pages(db, user, sources, kind)) as pages:
        async for page in pages:
            query = fragment_query(user, generation, kind, criteria, page, words, language, spans)
            if offset:
                ids = query.with_only_columns(f.id, maintain_column_froms=True).order_by(None)
                count = await db.scalar(select(func.count()).select_from(ids.subquery()))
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
                items.append(dict(row, explanation=info))
    return {"items": items, "more": False}
