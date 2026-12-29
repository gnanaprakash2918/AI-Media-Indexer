import asyncio
import base64
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from itertools import batched, islice, zip_longest
from textwrap import wrap
from typing import Literal, NamedTuple
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from pydantic import Field
from sqlalchemy import func, select

from indexer.api.deps import current, latest_revision, library, require, transaction, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.domain.types import Contract
from indexer.media.decode import frames
from indexer.policy.decide import decide
from indexer.providers.local import enabled, image_space, rank, text_space, unpack
from indexer.search import explain, people, rerank
from indexer.search.cues import latest_edits
from indexer.search.hybrid import review_index
from indexer.search.intent import MediaIntent, media_intent
from indexer.search.moments import combine, distinct_frames, spread_frames, visual_breaks
from indexer.search.nearby import Nearby
from indexer.search.sources import reviewed_pages, snapshot
from indexer.search.sparse import CaptionBM25
from indexer.search.timeline import timelines
from indexer.search.track_queries import (
    face_names,
    matches,
    observed_faces,
    paired_faces,
    reviewed_names,
)
from indexer.telemetry import fusion_summary, tracked
from indexer.worker.stages import text as captions

from . import search_pages as pages
from .review import playback_path
from .search import window


class Comparison(Contract):
    query: str = Field(min_length=1, max_length=160)
    channel: Literal["image", "subtitle"]


def sample(row):
    seen: dict[bytes, int] = {}
    with playback_path(row) as path:
        stride = max(1000, (row.duration_ms + 27) // 28)
        for start in range(0, row.duration_ms, stride):
            with closing(
                frames(
                    path, start, min(start + stride, row.duration_ms), allowed=(0, row.duration_ms)
                )
            ) as decoded:
                sample = next(decoded, None)
                if sample is None:
                    continue
                time, frame = sample
                pixels = (
                    frame.reformat(width=320, height=180, format="rgb24").to_ndarray().tobytes()
                )
                seen.setdefault(pixels, int(time))
    return list(seen.values()), [base64.b64encode(buf).decode() for buf in seen]


async def reviewed(db, user, video):
    row = (
        await db.execute(
            select(t.renditions, t.revisions.c.duration_ms)
            .join(t.revisions, t.revisions.c.id == t.renditions.c.revision_id)
            .where(
                latest_revision(user), within(t.renditions, user), t.revisions.c.video_id == video
            )
        )
    ).one_or_none()
    if not row:
        raise HTTPException(404)
    for purpose in ("search", "process", "playback"):
        if not await decide(db, user, row.revision_id, purpose, None, user["epoch"]):
            raise HTTPException(404)
    return row


async def visual_batch(db, user, revisions, question):
    """One ordered stream per authorized page. Retain scores, never a library-sized matrix."""
    table = t.frame_batches
    c = table.c
    query = (
        select(c.revision_id, c.times_ms, c.embeddings)
        .where(within(table, user), c.revision_id.in_(revisions), c.space == image_space())
        .order_by(c.revision_id, c.ordinal)
        .execution_options(yield_per=16)
    )
    hits: dict = defaultdict(list)
    async with db.stream(query) as stream:
        async for page in stream.partitions(8):
            # Check each boundary before joining, so a short row cannot borrow
            # vector bytes from the next revision. At most 8 x 16 frames.
            count = 0
            for _, times, raw in page:
                if not 1 <= len(times) <= 16 or len(raw) != len(times) * 768 * 4:
                    raise ValueError("Invalid frame batch")
                count += len(times)
            matrix = unpack(b"".join(raw for _, _, raw in page), count)
            # Keep the original dot-product shapes, including two-step queries.
            # Changing them can perturb nearly tied scores at the cutoff.
            start = 0
            for revision, times, _ in page:
                end = start + len(times)
                scores = matrix[start:end] @ question
                hits[revision].extend(zip(times, scores.tolist(), strict=True))
                start = end
            del matrix  # Release the packed buffer before fetching the next page.
    return hits


async def visual_scores(db, user, revision, question):
    hits = await visual_batch(db, user, [revision], question)
    return hits.get(revision, [])


async def visual_matches(db, user, revision, question):
    hits = await visual_scores(db, user, revision, question)
    return sorted(hits, key=lambda h: -h[1])


@tracked
async def question_vector(query):
    try:
        if len(query) > 160:
            # The local tower accepts eight clauses per call. Weight clauses
            # equally even when the last batch is shorter than the others.
            chunks = wrap(query, width=160, break_on_hyphens=False)
            total = None
            for group in batched(chunks, 8):
                vectors = await rank(
                    {
                        "channel": "image",
                        "operation": "questions",
                        "queries": list(group),
                        "retain": True,
                    },
                    range(len(group)),
                )
                part = vectors.sum(axis=0)
                total = part if total is None else total + part
            if total is None:
                raise ValueError("Empty visual query")
            return total / len(chunks)
        return (
            await rank(
                {"channel": "image", "operation": "question", "query": query, "retain": True}, [0]
            )
        )[0]
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        raise HTTPException(503, "Local frame encoder unavailable") from None


class FrameQuery(Contract):
    cursor: str | None = Field(default=None, pattern=pages.CURSOR_PATTERN)
    video_id: UUID | None = None
    query: str = Field(min_length=1, max_length=160)


class Related(FrameQuery):
    language: str | None = None


class FrameScan(FrameQuery):
    query: str = Field(min_length=1, max_length=4096)
    individual_frames: bool = Field(default=False, strict=True)
    bulk: bool = Field(default=False, strict=True)


VISUAL_LIMIT = 24


def sampled_frame(video, title, duration, ms, score):
    return {
        "video_id": video,
        "start_ms": ms,
        "clip_start_ms": max(0, ms - 2000),
        "match_end_ms": ms,
        "end_ms": min(duration, ms + 4000),
        "title": title,
        "score": round(score, 4),
    }


def frame_candidates(
    video, title, duration, hits, limit=VISUAL_LIMIT, *, edges=(), individual=False
):
    """Keep visually distinct times independent of transcript segmentation."""
    valid = (hit for hit in hits if 0 <= hit[0] < duration)
    # Inspection is an explicit request to see every indexed observation,
    # including nearby or weak samples. It never creates new fusion votes.
    peaks = valid if individual else distinct_frames(valid, edges=edges)
    if edges:
        # Apply the same ordering before both the per-video and global cutoffs.
        peaks = spread_frames(
            peaks,
            similarity=lambda h: round(h[1], 4),
            event=lambda h: bisect_right(edges, h[0]),
            event_count=len(edges) + 1,
            limit=limit,
        )
    for ms, score in islice(peaks, limit):
        yield dict(
            sampled_frame(video, title, duration, ms, score), visual_group=bisect_right(edges, ms)
        )


def text_scores(cues, vectors, query):
    """Validate row boundaries before packing a bounded matrix of current revisions."""
    current = ((c, vectors[c.id, c.version]) for c in cues if (c.id, c.version) in vectors)
    for batch in batched(current, 128):
        if any(len(v) != 4096 for _, v in batch):
            raise ValueError("Invalid text embedding length")
        matrix = unpack(b"".join(v for _, v in batch), len(batch), 1024)
        for (cue, _), score in zip(batch, matrix @ query, strict=True):
            yield cue.start_ms, float(score), cue.id


async def score_cues(db, user, ids, generation, language, question, check, missing, *, sparse=None):
    """Only current, published cue versions may contribute text scores."""
    o, pub, vec = t.observations.c, t.publications.c, t.cue_vectors.c
    edits = latest_edits(user)
    query = (
        select(
            o.id,
            o.revision_id,
            o.start_ms,
            o.end_ms,
            o.language,
            func.coalesce(edits.c.text, o.text).label("text"),
            func.coalesce(edits.c.new_revision, 0).label("version"),
        )
        .join(t.publications, pub.partition_id == o.partition_id)
        .outerjoin(edits, edits.c.target_ref == o.id)
        .where(
            within(t.observations, user),
            within(t.publications, user),
            o.channel == "subtitle",
            o.revision_id.in_(ids),
            pub.generation_id == generation,
        )
        .order_by(o.revision_id, o.start_ms, o.id)
    )
    if question is not None:
        query = query.add_columns(vec.version.label("encoded"), vec.embedding).outerjoin(
            t.cue_vectors,
            (vec.observation_id == o.id)
            & within(t.cue_vectors, user)
            & (vec.space == text_space()),
        )
    if language:
        query = query.where(o.language == language)
    if sparse is not None and question is None:
        query = await sparse.prefilter(db, query)
    cues: dict = defaultdict(list)
    scores: dict = defaultdict(list)
    pending: dict = defaultdict(dict)
    async with db.stream(query) as stream:
        async for page in stream.partitions(128):
            ready = []
            vectors = {}
            for row in page:
                # Do not retain the embedding on the result row.
                cue = Cue(
                    row.id,
                    row.revision_id,
                    row.start_ms,
                    row.end_ms,
                    row.language,
                    row.text,
                    row.version,
                )
                cues[cue.revision_id].append(cue)
                if question is None:
                    continue
                if row.encoded == row.version and row.embedding is not None:
                    ready.append(cue)
                    vectors[cue.id, cue.version] = row.embedding
                else:
                    # Spend the inference budget on distinct current inputs.
                    # Repeated captions still have independent evidence IDs.
                    todo = pending[cue.revision_id]
                    if cue.text in todo or len(todo) < 128:
                        todo.setdefault(cue.text, []).append(cue)
                    else:
                        missing.add("unindexed transcript cues")
            for cue, hit in zip(ready, text_scores(ready, vectors, question), strict=True):
                scores[cue.revision_id].append(hit)
    for revision, fallback in pending.items():
        try:
            data = await captions.encode(list(fallback), check)
            unique = [occurrences[0] for occurrences in fallback.values()]
            vectors = {(c.id, c.version): v for c, v in zip(unique, data, strict=True)}
            for occurrences, (_, value, _) in zip(
                fallback.values(), text_scores(unique, vectors, question), strict=True
            ):
                scores[revision].extend((c.start_ms, value, c.id) for c in occurrences)
            scores[revision].sort(key=lambda h: (h[0], h[2]))
        except (RuntimeError, ValueError, OSError, KeyError, TypeError):
            missing.add("multilingual")
    return cues, scores


class Cue(NamedTuple):
    id: UUID
    revision_id: UUID
    start_ms: int
    end_ms: int
    language: str | None
    text: str
    version: int


async def scored_sources(
    db,
    user,
    statement,
    visual,
    divisions=None,
    *,
    text=None,
    language=None,
    check=None,
    missing=None,
    need_cues=False,
    sparse=None,
    outlines=None,
):
    generation = await snapshot(db, user)
    if not generation:
        return
    async for page in reviewed_pages(db, user, statement, generation):
        ids = [row.id for row in page]
        frames = await visual_batch(db, user, ids, visual) if visual is not None else {}
        page_timelines = {}
        if frames and (
            outlines is not None or (divisions is not None and settings.hybrid_retrieval)
        ):
            eligible = [
                rev for rev in ids if len(frames.get(rev, ())) > (0 if outlines is not None else 1)
            ]
            if eligible:
                page_timelines = await timelines(
                    db, user, eligible, include_keys=outlines is not None
                )
        if outlines is not None:
            outlines.update(
                {row.video: page_timelines[row.id] for row in page if row.id in page_timelines}
            )
        cues, scores = (
            await score_cues(
                db, user, ids, generation, language, text, check, missing, sparse=sparse
            )
            if text is not None or need_cues
            else ({}, {})
        )
        for row in page:
            hits = frames.get(row.id, [])
            if divisions is not None and hits:
                divisions[row.video] = visual_breaks(hits, page_timelines.get(row.id))
            hits.sort(key=lambda h: -h[1])
            yield row, hits, cues.get(row.id, []), scores.get(row.id, [])


async def reviewed_mentions(db, user, query, video_ids, *, faces_only=False):
    words = query.strip().rstrip("?!.,").split()
    heads = people.label_heads(words)
    labels = await face_names(db, user, heads, video_ids)
    if not faces_only:
        voices = await reviewed_names(db, user, heads, video_ids, "voice")
        for head, choices in voices.items():
            labels.setdefault(head, set()).update(choices)
    try:
        return people.mask_mentions(words, labels) if labels else people.Mentions(query, ())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


async def reviewed_subject(db, user, query, video_ids):
    """Resolve action subjects against the caller's searchable face labels."""
    if caption := people.caption_scene(query):
        scene, phrase = caption
        subject = await reviewed_subject(db, user, scene, video_ids)
        if subject and subject.pair and subject.visual:
            return replace(subject, topic=phrase, quoted=True)
        return None
    subject = people.parse(query)
    found = None
    if leading := people.leading_pair(query, subject):
        first_name, tail = leading
        heads = (first_name.split()[0], tail.split()[0])
        found = await face_names(db, user, heads, video_ids)
        subject = people.bind_activity(first_name, tail, found, subject) or subject
    if not subject:
        return subject
    if len(query.strip()) > 160 and not subject.pair:
        return None
    if subject.pair and len(subject.visual) > 420:
        raise HTTPException(422, "Narrow the requested scene")
    if not subject.pair and subject.required == {"face"} and subject.visual:
        scoped = await reviewed_mentions(db, user, subject.label, video_ids, faces_only=True)
        if scoped.text == "PERSON_1" and scoped.names:
            return replace(subject, label=scoped.names[0], resolved_face=True)
        return subject
    candidate: people.Person | None = subject
    if not subject.pair:
        if subject.required or len(people.name_list(subject.label)) != 2:
            return subject
        candidate = people.visual_pair(subject.label, "")
    if not candidate or not candidate.pair:
        return subject
    if found is None:
        found = await face_names(db, user, candidate.pair, video_ids)
    if not found and not subject.pair:
        return subject

    def resolve(part):
        choices = found.get(part.lower(), set())
        # Exact labels still work as written. Never expand an ambiguous
        # token, guess a spelling, or merge people across recordings.
        return next(iter(choices)) if len(choices) == 1 else part

    first, second = candidate.pair
    return replace(candidate, pair=(resolve(first), resolve(second)))


@library.post("/search/related")
async def related(
    body: Related, request: Request, user=Depends(require("read")), db=Depends(transaction)
):
    from .search import planned_query

    ids = (body.video_id,) if body.video_id else ()
    async with planned_query(body.query, ids, request, user, db, fast=True) as (fresh, context):
        if context is None:
            raise HTTPException(503, "Could not interpret the participant conditions")
        subject = (
            context.subject
            if context.planned
            else await reviewed_subject(fresh, user, body.query, ids)
        )
        result = await multimodal(
            body, user, fresh, video_ids=ids, subject=subject, capture=context
        )
        if context.planned:
            result["interpretation"] = context.kind or "unavailable"
        return result


def label_terms(text):
    """Match whole words and short classes such as 'traffic light' in longer queries."""
    import re
    import unicodedata

    normalized = unicodedata.normalize("NFKC", text).strip().lower()
    words = re.findall(r"\w+", normalized)
    return sorted(
        {normalized, *(" ".join(words[i : i + n]) for i in range(len(words)) for n in (1, 2, 3))}
    )


@tracked
async def multimodal(
    body,
    user,
    db,
    *,
    video_ids=(),
    channels=(),
    literal=(),
    sparse_query=None,
    limit=12,
    require_overlap=False,
    progress=None,
    subject=None,
    visual_prompt=None,
    capture=None,
    use_reranker=True,
    for_review=False,
    pageable=False,
    individual_frames=False,
):
    def report(stage):
        if progress is not None:
            progress(stage)

    if require_overlap:
        # Literal rows have already passed scope, exact phrase and language filters.
        video_ids = tuple({hit["video_id"] for hit in literal})
        if not video_ids:
            return {"items": [], "missing": [], "visual": None}
    screen: dict = {"items": [], "more": False}
    events: list[dict] = []
    truncated = []
    person = None
    description = visual_prompt or body.query
    kind_hint = capture.kind if isinstance(capture, Nearby) else None
    if isinstance(capture, Nearby) and capture.planned:
        plan = media_intent(description, capture.routing)
    elif not channels and not require_overlap and not (subject and subject.pair):
        plan = media_intent(description, capture.routing if isinstance(capture, Nearby) else None)
    else:
        plan = MediaIntent(description, description, description)
    single = capture.single_channel if isinstance(capture, Nearby) and not subject else None
    channel_limit = None if pageable else 100
    if not channels and not require_overlap and subject and subject.pair:
        report("face")
        person = subject
        events, more = await paired_faces(
            db,
            user,
            subject.pair,
            video_ids,
            body.language,
            limit=None if subject.visual else channel_limit,
        )
        if more:
            truncated.append("face")
    elif not channels and not require_overlap and body.query.strip():
        import unicodedata

        if single in (None, "ocr"):
            report("ocr")
            screen = await matches(
                db,
                user,
                "ocr",
                selector=unicodedata.normalize("NFKC", plan.screen.strip()),
                video_ids=video_ids,
                limit=channel_limit,
                full_rows=pageable,
            )
        names = [body.query.strip().lower()]
        if subject and subject.label.lower() not in names:
            names.append(subject.label.lower())
        # The planner already bound an exact reviewed label in this scope.
        # An unrelated track with that label must not add a search stage,
        # a channel badge, or a truncation warning to a single-role query.
        roles = (
            subject.required
            if subject and subject.required and isinstance(capture, Nearby) and capture.planned
            else people.ROLES
        )
        for kind in ("sound", "object", "mask", "face", "voice"):
            if single and kind != single:
                continue
            if kind in people.ROLES and kind not in roles:
                continue
            report(kind)
            if kind == "sound":
                selectors = label_terms(plan.sound or description)
            elif kind == "object":
                selectors = label_terms(plan.visual)
            else:
                selectors = names if kind in people.ROLES else names[:1]
            page = await matches(
                db,
                user,
                kind,
                video_ids=video_ids,
                language=body.language,
                event_terms=selectors,
                limit=None
                if subject and (subject.visual or subject.topic) and kind in subject.required
                else channel_limit,
                full_rows=pageable
                and not (
                    subject and subject.visual and not subject.topic and kind in subject.required
                ),
            )
            events.extend(page["items"])
            if page["more"]:
                truncated.append(kind)
        if subject:
            # A complete reviewed label takes precedence over any inferred clause.
            for candidate in (people.Person(body.query.strip()), subject):
                if any(candidate.accepts(e) for e in events):
                    person = candidate
                    break
            if not person and (
                subject.resolved_face or (isinstance(capture, Nearby) and capture.planned)
            ):
                # A language constraint or intervening edit may remove all eligible
                # intervals. Do not silently retry as an unrestricted scene search.
                person = subject
    if single in ("ocr", "sound"):
        literal = ()
    signal_videos = {x["video_id"] for x in [*screen["items"], *events]}
    if (not channels or single == "subtitle") and not require_overlap:
        # A lexical match can still participate if its recording has no
        # current embeddings. Send it through the same playback checks.
        signal_videos.update(hit["video_id"] for hit in literal)
    visual_requested = single is None and (not channels or "frame" in channels)
    text_requested = single in (None, "subtitle") and (not channels or "subtitle" in channels)
    person_info = None
    if person:
        named = [e for e in events if person.accepts(e)]
        person_info = {
            "label": named[0]["label"] if named else person.label,
            "channels": sorted({e["kind"] for e in named}),
            "required": sorted(person.required),
            "visual": person.visual,
            "topic": person.topic,
        }
        if person.pair:
            person_info["pair"] = (
                [f["text"] for f in named[0]["faces"]] if named else list(person.pair)
            )
        if not named:
            return {
                "items": [],
                "person": person_info,
                "missing": [],
                "visual": None,
                "has_more": False,
                "limited_channels": truncated,
            }
        video_ids = tuple({e["video_id"] for e in named})
        if person.visual and not person.pair:
            await observed_faces(db, user, named)
        visual_requested = bool(person.visual)
        # Exact caption constraints are checked on projected cue text.
        text_requested = bool(person.topic) and not person.quoted
        plan = MediaIntent(person.visual, person.topic, "")
    sparse = (
        CaptionBM25(sparse_query, limit=channel_limit)
        if sparse_query and text_requested and not person and not require_overlap
        else None
    )
    missing = set()
    if visual_requested and not enabled():
        missing.add("visual")
        visual_requested = False
    if text_requested and not enabled("text_index"):
        missing.add("multilingual")
        text_requested = False
    if not visual_requested and not text_requested and not signal_videos and not sparse:
        fusion_summary([], missing, frames=0)
        return {"items": [], "missing": sorted(missing), "visual": None}
    if not body.query.strip():
        raise HTTPException(422)
    sources = []
    frame_count = 0
    video_count = 0
    unindexed = 0
    visual_results = []
    # Score only the authorized active projection. Never persist changes at query time.
    visual = None
    text_query = None
    try:
        if visual_requested:
            report("visual_query")
            visual = await question_vector(plan.visual)
    except HTTPException:
        missing.add("visual")

    async def check():
        if user["epoch"] != await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == user["library_id"])
        ):
            raise HTTPException(409)

    try:
        if text_requested:
            report("text_query")
            text_query = unpack((await captions.encode([plan.speech], check))[0], 1, 1024)[0]
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        missing.add("multilingual")
    candidates = (
        select(
            t.revisions.c.id,
            t.sources.c.id.label("video"),
            t.sources.c.title,
            t.revisions.c.duration_ms,
        )
        .join(t.sources, t.revisions.c.video_id == t.sources.c.id)
        .where(latest_revision(user), t.sources.c.state == "published")
        .order_by(t.sources.c.created_at.desc(), t.sources.c.id)
    )
    if video_ids:
        candidates = candidates.where(t.sources.c.id.in_(video_ids))
    if visual is None and text_query is None and not sparse:
        candidates = candidates.where(t.sources.c.id.in_(signal_videos))
    has_video = (
        select(t.renditions.c.id)
        .where(
            within(t.renditions, user),
            t.renditions.c.revision_id == t.revisions.c.id,
            t.renditions.c.mime.like("video/%"),
        )
        .exists()
        .label("has_video")
    )
    if visual is not None and text_query is not None:
        report("compare")
    elif visual is not None:
        report("frames")
    elif text_query is not None:
        report("semantic")
    outlines: dict | None = (
        {}
        if for_review and settings.hybrid_retrieval and not require_overlap and not person
        else None
    )
    divisions: dict = {}
    inspect_frames = (
        individual_frames and pageable and not (require_overlap or person or for_review)
    )
    async for row, hits, cues, texts in scored_sources(
        db,
        user,
        candidates.add_columns(has_video),
        visual,
        divisions=divisions,
        text=text_query,
        language=body.language,
        check=check,
        missing=missing,
        need_cues=bool(sparse or (person and person.topic)),
        sparse=sparse,
        outlines=outlines,
    ):
        if visual is not None and not hits and row.has_video:
            unindexed += 1
        if hits:
            frame_count += len(hits)
            video_count += 1
            if not require_overlap and not person:
                visual_results.extend(
                    frame_candidates(
                        row.video,
                        row.title,
                        row.duration_ms,
                        hits,
                        limit + 1 if pageable else VISUAL_LIMIT,
                        edges=divisions.get(row.video, ()),
                        individual=inspect_frames,
                    )
                )
        if sparse:
            sparse.add(row.video, row.title, row.duration_ms, cues)
        if hits or texts or row.video in signal_videos:
            sources.append((row.video, row.title, row.duration_ms, cues, hits, texts))
    if sparse:
        additional = sparse.finish()
        seen = {source[0] for source in sources}
        for hit in additional:
            if hit["video_id"] not in seen:
                sources.append((hit["video_id"], hit["title"], hit["duration_ms"], [], [], []))
                seen.add(hit["video_id"])
        literal = [*literal, *additional]
    if (
        capture
        and person
        and (person.pair or person.resolved_face)
        and person.visual
        and not person.topic
        and not body.language
        and visual is not None
    ):
        capture(await snapshot(db, user), person, events, sources)
    report("fusion")
    if person and unindexed:
        missing.add("visual")
    review_motion = bool(for_review and person and person.visual and kind_hint != "appearance")
    ranked = combine(
        sources,
        limit=None if pageable or review_motion else max(limit + 1, rerank.window_size()),
        literal=literal,
        require_overlap=require_overlap,
        screen=screen["items"],
        events=events,
        focus=plan.focus,
        weights=plan.channel_weights(),
        person=person,
        review_motion=review_motion,
        divisions=divisions,
    )
    for hit in ranked:
        hit["explanation"] = explain.combined(hit, require_overlap)
    if use_reranker and not require_overlap and (not channels or "subtitle" in channels):
        if ranked:
            report("rerank")
        ranked = await rerank.rerank(
            plan.speech,
            ranked,
            language=body.language,
            limit=rerank.window_size() if pageable else limit,
            speech_only=single == "subtitle",
        )
        await check()
    if review_motion:
        # Isolated observations can still be inspected manually. Keep them
        # from consuming all review slots ahead of checkable sequences.
        ranked.sort(key=lambda h: not h["matches"].get("frame", {}).pop("_reviewable", False))
    fusion_summary(
        ranked[:limit],
        missing,
        frames=frame_count,
        unindexed=unindexed,
        videos=video_count,
        candidates=len(ranked),
        count=len(events),
    )
    # The secondary track list retains full turns and appearances, including
    # portions outside the joint clip. Reserve space for each available kind.
    groups = [[e for e in events if e["kind"] == kind] for kind in ("face", "voice", "mask")]
    tracks = [event for batch in zip_longest(*groups) for event in batch if event]
    track_limit = limit if pageable else 18
    visual_limit = limit if pageable else VISUAL_LIMIT
    frames = explained_frames(visual_results, visual_limit + 1, individual=inspect_frames)
    return {
        "items": ranked[:limit],
        **({"_review": review_index(sources, outlines)} if outlines else {}),
        "person": person_info,
        "preferred_channels": sorted(plan.focus)
        if not person
        and any(
            match["score"] > 0
            for hit in ranked
            for kind, match in hit["matches"].items()
            if kind in plan.focus
        )
        else [],
        "has_more": len(ranked) > limit,
        "more_screen_text": screen["more"],
        "limited_channels": [*truncated, *(["ocr"] if screen["more"] else [])],
        "named_clips": None
        if person and person.required
        else {
            "items": tracks[:track_limit],
            "more": bool(set(truncated) & {"face", "voice", "mask"}) or len(tracks) > track_limit,
        },
        "missing": sorted(missing),
        "visual": {
            "frame_count": frame_count,
            "individual_frames": inspect_frames,
            "video_count": video_count,
            "unindexed_video_count": unindexed,
            "items": frames[:visual_limit],
            "has_more": len(frames) > visual_limit,
        }
        if visual is not None and not person
        else None,
    }


@library.post("/search/frames")
async def find_frames(body: FrameScan, user=Depends(require("read")), db=Depends(transaction)):
    if not enabled() or not body.query.strip():
        raise HTTPException(422)
    query = await question_vector(body.query)
    start = pages.offset(body)
    individual = getattr(body, "individual_frames", False)
    width = 512 if start and getattr(body, "bulk", False) else VISUAL_LIMIT
    end = start + width
    candidates = (
        select(
            t.revisions.c.id,
            t.sources.c.id.label("video"),
            t.sources.c.title,
            t.revisions.c.duration_ms,
        )
        .join(t.sources, t.revisions.c.video_id == t.sources.c.id)
        .where(
            latest_revision(user),
            t.sources.c.state == "published",
            t.revisions.c.id.in_(
                select(t.frame_batches.c.revision_id).where(within(t.frame_batches, user))
            )
            | select(t.renditions.c.id)
            .where(
                within(t.renditions, user),
                t.renditions.c.revision_id == t.revisions.c.id,
                t.renditions.c.mime.like("video/%"),
            )
            .exists(),
        )
    )
    if body.video_id:
        candidates = candidates.where(t.sources.c.id == body.video_id)
    items = []
    count = 0
    unindexed = 0
    candidates = candidates.order_by(t.sources.c.id)
    divisions: dict = {}
    async for row, hits, _, _ in scored_sources(db, user, candidates, query, divisions):
        if not hits:
            unindexed += 1
            continue
        count += len(hits)
        items.extend(
            frame_candidates(
                row.video,
                row.title,
                row.duration_ms,
                hits,
                end + 1,
                edges=divisions.pop(row.video, ()),
                individual=individual,
            )
        )
    frames = explained_frames(items, end + 1, individual=individual)
    cursor = pages.continuation(body, user, {}, [frames], start, width, len(frames) > end)
    return {
        "items": frames[start:end],
        "frame_count": count,
        "individual_frames": individual,
        "unindexed_video_count": unindexed,
        "next_cursor": cursor,
    }


def explained_frames(items, limit=VISUAL_LIMIT, *, individual=False):
    eligible = items if individual else (item for item in items if item["score"] > 0)
    ranked = sorted(eligible, key=lambda item: -item["score"])
    best = spread_frames(
        ranked,
        similarity=lambda item: item["score"],
        event=lambda item: (item["video_id"], item.get("visual_group")),
        limit=limit,
    )
    return [dict(item, explanation=explain.similarity(item)) for item in islice(best, limit)]


@library.get("/videos/{video_id}/indexed-frames")
async def indexed_frames(
    video_id: UUID, batch: int = 0, user=Depends(require("read")), db=Depends(transaction)
):
    if batch < 0 or batch > 2**31 - 1:
        raise HTTPException(422)
    row = await reviewed(db, user, video_id)
    f = t.frame_batches.c
    times = (
        (
            await db.execute(
                select(f.times_ms)
                .where(
                    within(t.frame_batches, user),
                    f.space == image_space(),
                    f.revision_id == row.revision_id,
                    f.ordinal.in_([batch, batch + 1]),
                )
                .order_by(f.ordinal)
            )
        )
        .scalars()
        .all()
    )
    return {"times_ms": times[0] if times else [], "has_next": len(times) > 1}


@library.post("/videos/{video_id}/similar")
async def similar(
    video_id: UUID,
    body: Comparison,
    request: Request,
    user=Depends(require("read")),
    db=Depends(transaction),
):
    if not enabled("image" if body.channel == "image" else "text_index") or not body.query.strip():
        raise HTTPException(404)
    row = await reviewed(db, user, video_id)
    if body.channel == "image":
        question = await question_vector(body.query)
        hits = await visual_matches(db, user, row.revision_id, question)
        if hits:
            return {
                "start_ms": hits[0][0],
                "score": round(hits[0][1], 4),
                "unique_samples": len(hits),
                "channel": "image",
                "indexed": True,
                "explanation": explain.similarity(
                    {"start_ms": hits[0][0], "score": round(hits[0][1], 4)}
                ),
            }
        times, samples = await asyncio.to_thread(sample, row)
    else:
        cues = (await window(video_id, 0, None, user, db))["items"]
        distinct: dict[str, int] = {}
        for cue in cues:
            distinct.setdefault(cue.text, cue.start_ms)
        samples = list(distinct)
        times = list(distinct.values())
    if not samples:
        raise HTTPException(422)
    # Release policy locks before GPU work. Recheck scope, source and edits before delivery.
    await db.commit()
    try:
        results = []
        for start in range(0, len(samples), 12):
            results.append(
                await rank(
                    {
                        "channel": body.channel,
                        "query": body.query,
                        "samples": samples[start : start + 12],
                    },
                    times[start : start + 12],
                )
            )
        result = max(results, key=lambda match: match["score"])
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        raise HTTPException(503, "Local retrieval unavailable") from None
    from indexer.db.session import engine

    async with engine.begin() as fresh:
        session = await current(request, fresh)
        actor = await require("read")(library_id=user["library_id"], session=session, db=fresh)
        if actor != user or (await reviewed(fresh, actor, video_id)).id != row.id:
            raise HTTPException(404)
        if (
            body.channel == "subtitle"
            and cues != (await window(video_id, 0, None, actor, fresh))["items"]
        ):
            raise HTTPException(409)
    return {
        **result,
        "unique_samples": len(times),
        "channel": body.channel,
        "explanation": explain.similarity(
            result, "frame" if body.channel == "image" else "transcript"
        ),
    }
