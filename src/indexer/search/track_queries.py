"""Authorized batch queries shared by track results and ordered evidence."""

from contextlib import aclosing
from itertools import batched

from sqlalchemy import BigInteger, Integer, Uuid, and_, column, func, or_, select, values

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
        conditions = [func.lower(k.label) == func.lower(selector), k.state != "uncertain"]
        if kind in ("face", "voice"):
            conditions.append(k.label != labels.original(user))
        return conditions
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


async def attach_tracks(db, user, hits):
    """Annotate final evidence with playback context. Never rank by incidental overlap."""
    spans = []
    for i, hit in enumerate(hits):
        if hit["channel"] not in ("frame", "paired", "subtitle", "face", "voice", "sound"):
            continue
        at = hit.get("frame_ms")
        start, end = (at, at + 1) if at is not None else (hit["start_ms"], hit["end_ms"])
        spans.append((i, hit["revision_id"], start, end))
    if not spans:
        return
    approved = await approved_purposes(db, user, list({s[1] for s in spans}))
    for kind in ("face", "voice", "sound"):
        eligible = [
            s for s in spans if kind in approved.get(s[1], ()) and hits[s[0]]["channel"] != kind
        ]
        if not eligible:
            continue
        bounds = (
            values(
                column("position", Integer),
                column("revision", Uuid),
                column("lo", BigInteger),
                column("hi", BigInteger),
            )
            .data(eligible)
            .cte()
        )
        pos = bounds.c.position
        # Bound each channel separately for every displayed moment. A crowd in an
        # early result must not displace all the examples in later recordings.
        candidates = (
            fragments(user, kind, [k.state != "uncertain"])
            .join(
                bounds,
                and_(
                    k.revision_id == bounds.c.revision,
                    f.start_ms < bounds.c.hi,
                    f.end_ms > bounds.c.lo,
                ),
            )
            .where(k.revision_id.in_(recordings(user, kind).with_only_columns(r.id).order_by(None)))
            .add_columns(
                pos,
                f.start_ms,
                f.end_ms,
                func.row_number().over(partition_by=pos, order_by=(f.start_ms, f.id)).label("n"),
            )
            .subquery()
        )
        query = (
            select(candidates)
            .where(candidates.c.n <= 4)
            .order_by(candidates.c.position, candidates.c.n)
        )
        for row in await db.execute(query):
            hit = hits[row.position]
            if row.n > 3:
                hit["more_tracks"] = True
            else:
                hit.setdefault("tracks", []).append(
                    {
                        "kind": kind,
                        "label": row.label,
                        "start_ms": row.start_ms,
                        "end_ms": row.end_ms,
                    }
                )


def fragments(user, kind, criteria):
    return (
        published_tracks(user, kind)
        .join(t.fragments, f.track_id == k.id)
        .where(within(t.fragments, user), *criteria)
    )


async def face_names(db, user, pair, video_ids):
    return await reviewed_names(db, user, pair, video_ids, "face")


async def reviewed_names(db, user, pair, video_ids, kind):
    """Find current reviewed aliases under the requested channel's own permissions.

    Do this before the co-observation join. A second name in a separate
    recording can make a first name ambiguous even if it never overlaps.
    """
    short = {part.lower() for part in pair if " " not in part}
    if not short or "principal_id" not in user or not await snapshot(db, user):
        return {}
    head = func.lower(func.split_part(k.label, " ", 1))
    criteria = [head.in_(short), k.state != "uncertain", k.label != labels.original(user)]
    matching = select(k.revision_id).where(within(t.tracks, user), k.kind == kind, *criteria)
    sources = recordings(user, kind).where(r.id.in_(matching))
    if video_ids:
        sources = sources.where(v.id.in_(video_ids))
    found: dict[str, set[str]] = {}
    async with aclosing(approved_pages(db, user, sources, kind)) as pages:
        async for page in pages:
            query = (
                fragments(user, kind, criteria)
                .where(k.revision_id.in_([row.id for row in page]))
                .with_only_columns(head, func.lower(k.label), maintain_column_froms=True)
                .distinct()
            )
            for word, label in await db.execute(query):
                found.setdefault(word, set()).add(label)
    return found


async def observed_faces(db, user, events):
    """Intersect authorized fragments with measured face ticks, before peak selection."""
    selected = {e["fragment_id"]: e for e in events if e["kind"] == "face"}
    for event in selected.values():
        event["observed"] = set()
    d = t.detections.c
    for batch in batched(selected, 512):
        query = select(d.fragment_id, d.pts, d.box["tb"]).where(
            within(t.detections, user),
            d.fragment_id.in_(batch),
            d.status == "observed",
            d["class"] == "face",
        )
        async with db.stream(query.execution_options(yield_per=512)) as stream:
            async for fragment, pts, tb in stream:
                if not tb or len(tb) != 2 or not all(isinstance(n, int) and n > 0 for n in tb):
                    continue
                event = selected[fragment]
                tick = pts * tb[0] * 1000 // tb[1]
                if event["start_ms"] <= tick < event["end_ms"]:
                    event["observed"].add(tick)


async def paired_faces(db, user, pair, video_ids, language, *, limit=100):
    """Action searches need all eligible times. Plain label lists can stop early."""
    generation = await snapshot(db, user)
    if not generation:
        return [], False
    names = [name.lower() for name in pair]
    criteria = [
        func.lower(k.label).in_(names),
        k.state != "uncertain",
        k.label != labels.original(user),
    ]
    d = t.detections.c
    current = fragments(user, "face", criteria).with_only_columns(
        k.revision_id, k.label, f.id, f.start_ms, f.end_ms, maintain_column_froms=True
    )
    matching = (
        select(k.revision_id)
        .where(within(t.tracks, user), k.kind == "face", *criteria)
        .group_by(k.revision_id)
        .having(func.count(func.distinct(func.lower(k.label))) == 2)
    )
    sources = recordings(user, "face").where(r.id.in_(matching))
    if video_ids:
        sources = sources.where(v.id.in_(video_ids))
    events: list[dict] = []
    async with aclosing(approved_pages(db, user, sources, "face")) as pages:
        async for page in pages:
            videos = {row.id: row.video_id for row in page}
            # Resolve corrections once per fragment, before the much larger
            # detection join. Otherwise PostgreSQL can look up a label per tick.
            tracks = (
                current.where(k.revision_id.in_(list(videos))).cte().prefix_with("MATERIALIZED")
            )
            eligible = (
                select(tracks, d.pts, d.box["tb"].label("tb"))
                .join_from(tracks, t.detections, d.fragment_id == tracks.c.id)
                .where(within(t.detections, user), d.status == "observed", d["class"] == "face")
                .cte()
            )
            a, b = eligible.alias(), eligible.alias()
            start = func.greatest(a.c.start_ms, b.c.start_ms)
            end = func.least(a.c.end_ms, b.c.end_ms)
            # Tracks can bridge missed detections. Join on the original clock
            # before converting to the visual index's integer milliseconds.
            keys = (
                a.c.revision_id,
                a.c.tb,
                a.c.id,
                a.c.label,
                a.c.start_ms,
                a.c.end_ms,
                b.c.id,
                b.c.label,
                b.c.start_ms,
                b.c.end_ms,
            )
            pairs = (
                select(*keys, func.array_agg(a.c.pts))
                .join_from(
                    a,
                    b,
                    and_(a.c.revision_id == b.c.revision_id, a.c.pts == b.c.pts, a.c.tb == b.c.tb),
                )
                .where(
                    func.lower(a.c.label) == names[0],
                    func.lower(b.c.label) == names[1],
                    a.c.start_ms < b.c.end_ms,
                    b.c.start_ms < a.c.end_ms,
                )
                .group_by(*keys)
                .order_by(a.c.revision_id, start, end, a.c.id, b.c.id)
            )
            if language:
                o, p = t.observations.c, t.publications.c
                pairs = pairs.where(
                    select(o.id)
                    .join(t.publications, p.partition_id == o.partition_id)
                    .where(
                        within(t.observations, user),
                        within(t.publications, user),
                        p.generation_id == generation,
                        o.revision_id == a.c.revision_id,
                        o.channel == "subtitle",
                        o.language == language,
                        o.start_ms < end,
                        o.end_ms > start,
                    )
                    .correlate(a, b)
                    .exists()
                )
            # Never take the earliest intervals as a proxy for visual relevance.
            # Stream the projection so the full SQL result isn't buffered as well.
            async with db.stream(pairs.execution_options(yield_per=256)) as stream:
                async for revision, tb, first, one, a0, a1, second, two, b0, b1, ticks in stream:
                    if not tb or len(tb) != 2 or not all(isinstance(n, int) and n > 0 for n in tb):
                        continue
                    left, right = max(a0, b0), min(a1, b1)
                    observed = {pts * tb[0] * 1000 // tb[1] for pts in ticks}
                    observed = {ms for ms in observed if left <= ms < right}
                    if not observed:
                        continue
                    if limit is not None and len(events) >= limit:
                        return events, True
                    events.append(
                        {
                            "kind": "face",
                            "video_id": videos[revision],
                            "start_ms": left,
                            "end_ms": right,
                            "label": f"{one} and {two}",
                            "observed": observed,
                            "faces": [
                                {"fragment_id": first, "text": one, "at": a0, "end_ms": a1},
                                {"fragment_id": second, "text": two, "at": b0, "end_ms": b1},
                            ],
                        }
                    )
    return events, False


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
    if kind == "voice" and words:
        # A shared caption cannot identify which simultaneous speaker said it.
        query = query.where(t.turns.c.overlap_group.is_(None))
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
    full_rows=False,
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
            if limit is None and not full_rows:
                # The visual ranker only needs the scoped interval and label.
                # Avoid one box and caption lookup per fragment for long tracks.
                intervals = query.with_only_columns(
                    v.id.label("video_id"),
                    k.label,
                    k.kind,
                    f.id.label("fragment_id"),
                    f.start_ms,
                    f.end_ms,
                    t.turns.c.overlap_group.is_not(None).label("overlap"),
                    maintain_column_froms=True,
                )
                async with db.stream(intervals.execution_options(yield_per=256)) as stream:
                    async for interval in stream.mappings():
                        items.append(dict(interval))
                continue
            if offset:
                ids = query.with_only_columns(f.id, maintain_column_froms=True).order_by(None)
                count = await db.scalar(select(func.count()).select_from(ids.subquery()))
                if count <= offset:
                    offset -= count
                    continue
            if limit is not None:
                query = query.offset(offset).limit(limit + 1 - len(items))
            offset = 0
            async with db.stream(query.execution_options(yield_per=256)) as rows:
                async for row in rows.mappings():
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
