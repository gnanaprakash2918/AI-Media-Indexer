import asyncio
import json
import time
from contextlib import aclosing, asynccontextmanager
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import Depends, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import Field
from sqlalchemy import func, literal, select, true

from indexer.api.deps import (
    latest_revision,
    library,
    read_access,
    read_db,
    request_engine,
    require,
    transaction,
    within,
)
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.policy.decide import approved_hits, decide, decide_many
from indexer.providers import clips, grounding
from indexer.providers.local import enabled, image_space
from indexer.providers.prompts import scene_v1
from indexer.search import explain, rerank
from indexer.search.agent import interpreted_plan, plan
from indexer.search.aggregate import parse_measure
from indexer.search.cues import latest_edits, projected_revision, projected_text, term_match
from indexer.search.multimodal import MAX_CLOSE
from indexer.search.nearby import Nearby, scene_samples
from indexer.search.parse import Lookup, parse_subtitles
from indexer.search.sources import snapshot
from indexer.search.track_ids import TrackRef
from indexer.telemetry import emit, tracked

from . import search_pages as pages
from .jobs import resumable_jobs
from .search_contracts import CatalogPage, SearchResult


class Filters(Contract):
    video_ids: tuple[UUID, ...] = ()
    channels: tuple[str, ...] = ()
    track_id: UUID | None = None
    group_id: UUID | None = None
    language: str | None = None


class Search(Contract):
    query: str = Field(min_length=1, max_length=4096)
    language: str = "und"
    mode: Literal["fast", "accurate", "exhaustive"] = "fast"
    rerank: bool = Field(default=True, strict=True)
    individual_frames: bool = Field(default=False, strict=True)
    filters: Filters = Filters()
    offset: int = Field(default=0, ge=0)
    cursor: str | None = Field(default=None, pattern=pages.CURSOR_PATTERN)
    limit: int = Field(default=20, ge=1, le=100)
    bulk: bool = Field(
        default=False, strict=True, description="Expand continuation pages for Load all."
    )


o = t.observations.c
v = t.sources.c
r = t.revisions.c
pub = t.publications.c
CATALOG_BATCH = 512
CatalogView = Literal["full", "summary", "names"]


catalog_reader = Depends(read_access("read"))


@library.get("/videos", response_model=CatalogPage)
async def videos(user=catalog_reader, db=read_db, *, view: CatalogView = "full"):
    generation = await snapshot(db, user)
    statement = (
        select(v.id, v.title, r.id.label("revision"))
        .select_from(t.sources)
        .join(t.revisions, r.video_id == v.id)
        .where(latest_revision(user), within(t.sources, user), v.state == "published")
        .order_by(v.created_at.desc(), v.id.desc())
        .execution_options(yield_per=CATALOG_BATCH)
    )
    if view != "names":
        media = t.renditions.c
        statement = statement.add_columns(r.duration_ms, media.id.label("asset")).outerjoin(
            t.renditions,
            within(t.renditions, user) & (media.revision_id == r.id) & (media.mime == "video/mp4"),
        )
    # Dashboard counts, graph context, review tools and search selectors all
    # consume this snapshot. Denials must never mask older, permitted rows.
    items = []
    if generation:
        async with db.stream(statement) as stream:
            async for page in stream.partitions(CATALOG_BATCH):
                items.extend(await video_page(db, user, page, generation, view))
    return {
        "items": items,
        "next_cursor": None,
        "snapshot": generation,
        "epoch": str(user["epoch"]),
    }


async def video_page(db, user, rows, generation, view: CatalogView):
    items = {}
    allowed = (
        await decide_many(
            db, user, [r.revision for r in rows], ("search",), generation, user["epoch"]
        )
        if generation
        else set()
    )
    if view == "names":
        return [{"id": row.id, "title": row.title} for row in rows if row.revision in allowed]
    # Only the management screens need job state, reindex eligibility and clips.
    full = view == "full"
    clip_space = clips.active_space() if full else None
    recovery = await resumable_jobs(db, user, allowed) if full else {}
    # The catalog only needs a poster, not the player's full coverage report.
    # Search alone cannot disclose an asset. /media rechecks every byte request.
    candidates = [row.revision for row in rows if row.asset and row.revision in allowed]
    playable = await decide_many(db, user, candidates, ("playback",), generation, user["epoch"])
    rebuildable = set()
    if full and user.get("role") == "reviewer" and clips.allowed() and enabled():
        rebuildable = await decide_many(
            db, user, candidates, ("process",), generation, user["epoch"]
        )
    for row in rows:
        if row.revision in allowed:
            items[row.revision] = {
                "id": row.id,
                "title": row.title,
                "duration_ms": row.duration_ms,
                "frame_count": 0,
                "preview_asset_id": row.asset if row.revision in playable else None,
                "cue_count": 0,
            }
            if full:
                items[row.revision].update(
                    clip_count=0 if clip_space and row.asset else None,
                    can_reindex=row.revision in rebuildable,
                    resumable=recovery.get(row.revision, []),
                )
    if items:
        # Use exactly the authorized latest revisions from this page in both
        # aggregates. Do not resolve the latest revision again by video ID.
        frames = t.frame_batches.c
        spaces = [image_space()]
        if clip_space:
            spaces.append(clip_space)
        counts = await db.execute(
            select(
                frames.revision_id, frames.space, func.sum(func.jsonb_array_length(frames.times_ms))
            )
            .where(
                within(t.frame_batches, user),
                frames.revision_id.in_(allowed),
                frames.space.in_(spaces),
            )
            .group_by(frames.revision_id, frames.space)
        )
        for revision, space, count in counts:
            items[revision]["clip_count" if space == clip_space else "frame_count"] = count
        counts = await db.execute(
            select(o.revision_id, func.count(o.id))
            .join(t.publications, pub.partition_id == o.partition_id)
            .where(
                within(t.observations, user),
                within(t.publications, user),
                o.revision_id.in_(allowed),
                pub.generation_id == generation,
                o.channel == "subtitle",
            )
            .group_by(o.revision_id)
        )
        for revision, count in counts:
            items[revision]["cue_count"] = count
    return list(items.values())


@library.post(
    "/search",
    name="search",
    response_model=SearchResult,
    response_model_exclude_unset=True,
    responses={
        200: {
            "content": {
                "text/event-stream": {
                    "schema": {
                        "type": "string",
                        "description": "Server-sent events. Each parsed event and data pair follows SearchEvent.",
                    },
                    "x-event-schema": {"$ref": "#/components/schemas/SearchEvent"},
                }
            }
        }
    },
)
async def post_search(
    body: Search,
    request: Request,
    user=Depends(require("read")),
    db=Depends(transaction),
    accept: Annotated[str, Header()] = "application/json",
):
    from .stats import analysis_gaps

    gaps = (
        {}
        if body.filters.channels == ("subtitle",)
        else await analysis_gaps(db, user, body.filters.video_ids)
    )
    return await search(body, user, db, accept, request, gaps=gaps)


def include_coverage(result, body, gaps):
    if not gaps or result.get("state") == "unavailable":
        return result
    kinds = (result["track_kind"],) if result.get("track_kind") else body.filters.channels
    selected = {key: [k for k in values if not kinds or k in kinds] for key, values in gaps.items()}
    if any(selected.values()):
        result["coverage"] = {
            **(result.get("coverage") or {}),
            **selected,
            "complete_for_indexed_scope": False,
        }
        if result["state"] == "complete":
            result["state"] = "partial"
    return result


async def search(body, user, db, accept="application/json", request=None, *, gaps=None):
    if accept.split(";", 1)[0].strip().lower() == "text/event-stream":
        return StreamingResponse(
            search_events(body, user, db, request, gaps=gaps),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "Vary": "Accept", "X-Accel-Buffering": "no"},
        )
    return include_coverage(await collected(body, user, db, request=request), body, gaps)


def packet(event, payload):
    data = json.dumps(jsonable_encoder(payload), separators=(",", ":"), allow_nan=False)
    return f"event: {event}\ndata: {data}\n\n"


class SearchStream:
    """Only fixed stage names and relative times go into the progress log."""

    def __init__(self):
        self.start = time.monotonic()
        # A concurrent publication can require a second pass. Reserve room
        # for both pairs of previews, a restart and the completion sentinel.
        self.events: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)

    def report(self, stage):
        if self.events.qsize() < self.events.maxsize - 6:
            elapsed = round((time.monotonic() - self.start) * 1000)
            self.events.put_nowait(packet("progress", {"stage": stage, "elapsed_ms": elapsed}))


async def search_events(body, user, db, request=None, *, gaps=None):
    stream = SearchStream()

    async def produce():
        # A disconnected response may look successful to the dependency.
        # Explicitly release the read after a cancelled database operation.
        try:
            return include_coverage(await collected(body, user, db, stream, request), body, gaps)
        finally:
            try:
                await db.rollback()
            finally:
                stream.events.put_nowait(None)

    task = asyncio.create_task(produce())
    try:
        while (event := await stream.events.get()) is not None:
            if task.done() and event.startswith(("event: captions\n", "event: ranking\n")):
                continue
            yield event
        yield packet("result", await task)
    except HTTPException as exc:
        yield packet("error", {"status": exc.status_code})
    except TimeoutError:
        yield packet("error", {"status": 504})
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def compare_leaders(body, result, request, user, db, preview, capture=None):
    """Compare eligible sampled frames under the same rules in both search modes."""
    retrieval = result.get("retrieval") or {}
    if (
        request is not None
        and body.rerank
        and len(body.query) <= 420
        and not body.filters.channels
        and result.get("snapshot")
        and retrieval.get("items")
        and not retrieval.get("constrained")
        and not retrieval.get("query_shortened")
    ):
        from .multimodal import refine

        person = retrieval.get("person")
        if not person or person["visual"]:
            await refine(
                person["visual"] if person else body.query.strip(),
                result,
                request,
                user,
                db,
                preview,
                decision=capture.routing if isinstance(capture, Nearby) else None,
                planner=capture.model if isinstance(capture, Nearby) else None,
                depth=MAX_CLOSE if body.mode == "fast" and body.limit < MAX_CLOSE else None,
            )


async def collected(body, user, db, stream=None, request=None):
    from . import agent

    try:
        return await collect_once(body, user, db, stream, request)
    except agent.NewGeneration:
        # Only a newer publication under unchanged policy can be retried.
        # Never replay a cursor, a denied session, or a stale edit.
        if request is None or body.cursor or body.offset or body.mode != "fast":
            raise
    if await request.is_disconnected():
        raise HTTPException(499)
    async with request_engine(request).begin() as fresh:
        await agent.check_actor(fresh, request, user)
        if stream is not None:
            stream.report("restart")
        return await collect_once(body, user, fresh, stream, request)


def free_text(query):
    from . import compound
    from .tracks import track_query

    # Explicit grammar controls exact text, identities, order and aggregation.
    return (
        query.strip()
        and not any(mark in query for mark in '"\u201c\u201d')
        and not track_query(query)
        and not parse_measure(query)
        and not compound.parse(query)
    )


def constrain_intent(decision, channels):
    """An explicit source filter is an upper bound on the planner's choices."""
    if not channels:
        return decision
    return scene_v1.Intent(
        kind=decision.kind if "frame" in channels else "other",
        visual=decision.visual if "frame" in channels else "",
        speech=decision.speech if "subtitle" in channels else "",
    )


@asynccontextmanager
async def planned_query(
    query, ids, request, user, db, *, channels=(), model=None, stream=None, fast=False
):
    """Classify once outside publication locks, then recheck the caller and labels."""
    from indexer.search.people import Mentions

    from . import agent
    from .similar import reviewed_mentions

    if request is None or not free_text(query):
        yield db, Nearby()
        return
    available = grounding.available()
    if not available and (channels or not (enabled() or enabled("text_index"))):
        yield db, Nearby()
        return
    generation = await snapshot(db, user)
    if not generation:
        yield db, Nearby()
        return
    mentions = Mentions(query, ()) if channels else await reviewed_mentions(db, user, query, ids)

    def context(decision=None):
        if decision is None and mentions.names and mentions.text != "PERSON_1":
            # Never remove extra conditions and return every hit for this name.
            return None
        return Nearby(
            decision, model if decision else None, mentions.subject(decision), planned=True
        )

    if not available:
        yield db, context()
        return
    await db.commit()
    owned = model is None
    if owned:
        model = grounding.Grounder(request.is_disconnected)
    try:
        if stream:
            stream.report("agent_plan")
        try:
            decision = await model.classify(mentions.text, named=bool(mentions.names))
            decision = constrain_intent(decision, channels)
        except ConnectionAbortedError:
            raise HTTPException(499) from None
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, TimeoutError):
            decision = None
        if (
            decision
            and mentions.names
            and any(
                f"PERSON_{i}" in phrase.upper()
                for i in range(1, len(mentions.names) + 1)
                for phrase in (decision.visual, decision.speech, decision.screen, decision.sound)
            )
        ):
            decision = None
        if not decision or (fast and decision.kind != "motion"):
            await model.close()
        async with request_engine(request).begin() as fresh:
            await agent.renew(fresh, request, user, generation)
            if mentions.names and mentions != await reviewed_mentions(fresh, user, query, ids):
                raise HTTPException(409)
            yield fresh, context(decision)
    finally:
        if owned:
            await model.close()


async def collect_once(body, user, db, stream, request):
    filters = body.filters
    if filters.track_id or filters.group_id or body.offset:
        return await collect_ranked(body, user, db, stream, request, Nearby())
    async with planned_query(
        body.query,
        filters.video_ids,
        request,
        user,
        db,
        channels=filters.channels,
        stream=stream,
        fast=body.mode != "accurate",
    ) as (connection, context):
        if context is None:
            if body.cursor:
                raise HTTPException(409)
            return {
                "kind": "media",
                "state": "unavailable",
                "interpretation": "unavailable",
                "epoch": str(user["epoch"]),
                "run_id": uuid4(),
                "next_cursor": None,
                "items": [],
                "citations": [],
                "answer": None,
                "coverage": {"complete_for_indexed_scope": False},
            }
        result = await collect_ranked(body, user, connection, stream, request, context)
        if context.planned:
            result["interpretation"] = context.kind or "unavailable"
            if not context.decision:
                result["state"] = "partial"
        return result


async def collect_ranked(body, user, db, stream, request, nearby):
    start = pages.offset(body)
    if start and body.offset:
        raise HTTPException(422)
    # Only the response is paginated. Rebuild the ordered prefix against
    # current permissions so old results cannot be replayed after withdrawal.
    small_page = (
        body.limit < MAX_CLOSE
        and body.rerank
        and request is not None
        and body.mode == "fast"
        and nearby.decision is not None
        and nearby.kind in ("motion", "appearance")
        and clips.reranker_available()
    )
    depth = start + pages.width(body, start)
    if small_page:
        depth = max(depth, MAX_CLOSE)
    window = body.model_copy(update={"limit": depth}) if depth != body.limit else body
    result = await _search(window, user, db, None if start else stream, request, nearby)
    result["kind"] = next((key for key in ("agent", "tracks", "measure") if key in result), "media")
    retrieval = result.get("retrieval") or {}
    if result["kind"] == "media":
        if small_page:
            # Reproduce the same comparison before checking the cursor. Never
            # stream candidates outside the requested page as a preview.
            await compare_leaders(body, result, request, user, db, lambda: None, nearby)
        pages.page(body, user, result, start)
    elif start:
        raise HTTPException(409)
    if (
        not start
        and not small_page
        and (body.mode == "fast" or (body.mode == "accurate" and retrieval.get("person")))
    ):

        def preview():
            if stream and body.mode == "fast":
                stream.events.put_nowait(packet("ranking", result))

        await compare_leaders(body, result, request, user, db, preview, nearby)
    if (
        not start
        and nearby.frames
        and nearby.generation
        and nearby.kind not in ("appearance", "other")
    ):
        if db.in_transaction():
            suggestions = await nearby.review(db, user)
        elif request is not None:
            from .agent import renew

            async with request_engine(request).begin() as fresh:
                await renew(fresh, request, user, nearby.generation)
                suggestions = await nearby.review(fresh, user)
        else:
            suggestions = []
        if (
            suggestions
            and nearby.kind == "motion"
            and nearby.model
            and request is not None
            and not (result.get("agent") or {}).get("answer")
        ):
            if db.in_transaction():
                await db.commit()
            suggestions = await check_scene(nearby, suggestions, request, user)
        if suggestions and suggestions[0].get("action_supported"):
            best = suggestions.pop(0)
            result["best_scene"] = {
                key: best[key]
                for key in (
                    "video_id",
                    "title",
                    "start_ms",
                    "end_ms",
                    "frame_ms",
                    "action_supported",
                    "observations",
                )
            }
        if suggestions:
            result["nearby"] = suggestions
    pages.annotate(body.query, result)
    emit(
        "search.complete",
        mode=body.mode,
        cues=len(result.get("items", [])),
        results=len(retrieval.get("items", []))
        + len((result.get("agent") or {}).get("items", []))
        + len((result.get("tracks") or {}).get("items", [])),
        outcome=result.get("state"),
        generation_id=result.get("snapshot"),
    )
    return result


async def check_scene(nearby, suggestions, request, user):
    """Check the action in an occlusion without attributing it to a face."""
    from indexer.db.session import settings
    from indexer.policy.tracks import permitted
    from indexer.search.agent import packet as model_packet

    from .agent import frame_image, renew
    from .similar import reviewed

    hit = suggestions[0]
    if "observations" not in hit:
        return suggestions
    async with request_engine(request).begin() as fresh:
        await renew(fresh, request, user, nearby.generation)
        source = await reviewed(fresh, user, hit["video_id"])
        if not await permitted(fresh, user, source.revision_id, "face"):
            raise HTTPException(409)
        samples = scene_samples(
            nearby.times[hit["video_id"]],
            hit["frame_ms"],
            source.duration_ms,
            settings.visual_review_budget,
        )
        evidence = []
        try:
            for number, (_, _, ticks) in enumerate(samples, 1):
                for at in ticks:
                    image = await asyncio.to_thread(frame_image, source, at)
                    if not image:
                        raise ValueError("Missing sampled frame")
                    evidence.append({"id": number, "channel": "frame", "image": image})
        except (OSError, ValueError, RuntimeError):
            evidence = []
    span = None
    rejected = False
    if evidence and len({t for _, _, ticks in samples for t in ticks}) >= 3:
        try:
            raw = await nearby.model.predict(
                scene_v1.CHECK,
                model_packet(
                    scene=nearby.description,
                    valid_ids=", ".join(str(i) for i in range(1, len(samples) + 1)),
                ),
                evidence,
                110,
            )
            verdict = scene_v1.Check.model_validate_json(raw)
            span = verdict.span(samples, hit["frame_ms"])
            rejected = not verdict.supported
        except ConnectionAbortedError:
            raise HTTPException(499) from None
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, TimeoutError):
            pass
    async with request_engine(request).begin() as fresh:
        await renew(fresh, request, user, nearby.generation)
        current = await nearby.review(fresh, user)
        if not current or current[0] != hit:
            raise HTTPException(409)
        if rejected:
            return current[1:]
        if span:
            current[0].update(action_supported=True, start_ms=span[0], end_ms=span[1])
        return current


async def _search(body, user, db, stream=None, request=None, capture=None):
    from . import agent, compound
    from .measure import measure
    from .tracks import query_matches, track_query

    def report(stage):
        if stream is not None:
            stream.report(stage)

    filters = body.filters
    accurate = body.mode == "accurate"
    if accurate:
        if filters.channels or len(filters.video_ids) > 1:
            raise HTTPException(
                422, "Accurate search needs All media and one recording or the library"
            )
        report("agent_plan")
    if body.mode == "exhaustive" and filters.channels != ("subtitle",):
        raise HTTPException(422, "Exhaustive matching is available for transcripts only")
    if plan := parse_measure(body.query):
        if body.cursor:
            raise HTTPException(422)
        report("measure")
        return await measure(db, user, body, plan)
    if (
        not filters.channels
        and not (filters.track_id or filters.group_id or body.offset)
        and (joint := compound.parse(body.query))
    ):
        report("joint")
        if accurate and not filters.language:
            if body.cursor:
                raise HTTPException(422)
            return await agent.accurate_search(body, request, user, db, report, None)
        return await compound.search(db, user, joint, body)
    parsed = track_query(body.query)
    if parsed and parsed[0] == "track" and filters.channels:
        allowed = {"face", "voice"}.intersection(filters.channels)
        if len(allowed) == 1:
            parsed = (next(iter(allowed)), parsed[1], parsed[2])
        elif not allowed:
            raise HTTPException(422, "Select All media for a track ID")
    if (
        parsed
        and parsed[0] in ("face", "voice")
        and isinstance(parsed[1], (TrackRef, int))
        and filters.channels
        and parsed[0] not in filters.channels
    ):
        raise HTTPException(422, "Select All media for a track ID")
    if parsed and (not filters.channels or parsed[0] == "track" or parsed[0] in filters.channels):
        if body.cursor:
            raise HTTPException(422)
        kind, selector, words = parsed
        report("tracks")
        found = await query_matches(
            db,
            user,
            kind,
            video_ids=filters.video_ids,
            track_id=filters.track_id,
            group_id=filters.group_id,
            selector=selector,
            exact_name=kind in ("face", "voice") and isinstance(selector, str),
            words=words,
            language=filters.language,
            limit=body.limit,
            offset=body.offset,
        )
        return {
            "items": [],
            "citations": [],
            "tracks": found,
            "track_kind": found["items"][0]["kind"] if found["items"] else kind,
            "state": "partial" if found["more"] else "complete",
            "epoch": str(user["epoch"]),
            "run_id": uuid4(),
            "answer": None,
        }
    if filters.track_id or filters.group_id or body.offset:
        raise HTTPException(422)
    from .similar import reviewed_subject

    planned = isinstance(capture, Nearby) and capture.planned
    subject = (
        capture.subject
        if planned
        else await reviewed_subject(db, user, body.query, filters.video_ids)
        if not filters.channels
        else None
    )
    try:
        if planned:
            action = interpreted_plan(body.query, capture.decision)
            lookup = Lookup("terms", action.query if action.tool == "caption" else body.query)
        else:
            lookup = parse_subtitles(body.query)
    except ValueError:
        if not subject or not subject.quoted:
            raise HTTPException(422) from None
        lookup = Lookup("terms", body.query)
    if lookup.kind in ("exact", "question") and not (subject and subject.pair):
        subject = None
    if subject and subject.pair:
        # A caption mentioning the names cannot prove simultaneous appearance.
        lookup = Lookup("unsupported", "")
    if accurate and (lookup.visual or lookup.kind not in ("exact", "question")):
        # Keep deterministic track constraints intact. A semantic rewording
        # cannot satisfy a request for a specific person or a literal phrase.
        if lookup.visual:
            use_agent = True
        elif subject and (subject.pair or subject.resolved_face):
            use_agent = bool(subject.visual)
        elif planned and subject:
            use_agent = False
        else:
            use_agent = not subject or not await agent.has_named_track(
                db, user, subject, filters.video_ids
            )
        if use_agent:
            if body.cursor:
                raise HTTPException(409)
            return await agent.accurate_search(body, request, user, db, report, subject, capture)
    return await media_matches(body, user, db, lookup, subject, report, stream, capture)


async def media_matches(
    body, user, db, lookup, subject, report, stream=None, capture=None, *, for_review=False
):
    """Retrieve and rank once. Accurate checks the visual candidates before delivery."""
    from .similar import Related, multimodal
    from .tracks import overlap_clips

    filters = body.filters
    if lookup.visual and filters.channels and not {"subtitle", "frame"}.issubset(filters.channels):
        raise HTTPException(422, "Use All media for a combined query")
    text_only = bool(filters.channels) and "frame" not in filters.channels
    event_only = isinstance(capture, Nearby) and capture.single_channel in ("sound", "ocr")
    rescore = body.rerank and text_only and lookup.kind == "terms" and body.mode == "fast"
    request = body
    if rescore:
        request = body.model_copy(update={"limit": max(body.limit, rerank.window_size())})
    elif not text_only and lookup.kind == "terms" and for_review:
        request = body.model_copy(update={"limit": 100})
    if (
        not event_only
        and lookup.kind != "unsupported"
        and (not filters.channels or "subtitle" in filters.channels)
    ):
        report("subtitles")
    if event_only:
        result = empty_transcript(body, user, await snapshot(db, user))
    elif not text_only and not for_review and lookup.kind in ("terms", "exact", "question"):
        # A late phrase can be the only one supported by a matching image.
        # Every page must rank the same authorized set before slicing.
        result = await transcript_matches(request, user, db, lookup, all_terms=True)
    else:
        result = await transcript_matches(request, user, db, lookup)
    # Do not preview the lexical side of an unsatisfied conjunction, an
    # inferred answer, a filtered-out channel or an aggregate.
    if (
        stream is not None
        and result["items"]
        and not lookup.visual
        and not (subject and subject.required)
        and lookup.kind in ("exact", "terms")
        and (not filters.channels or "subtitle" in filters.channels)
    ):
        keys = ("id", "video_id", "start_ms", "end_ms", "title", "excerpt")
        clips = [{key: row[key] for key in keys} for row in result["items"][: min(body.limit, 3)]]
        stream.events.put_nowait(packet("captions", {"items": clips}))

    if text_only:
        if rescore and result["items"]:
            report("rerank")
            ordered = await rerank.rerank(
                lookup.text, result["items"], language=filters.language, limit=body.limit
            )
            if user["epoch"] != await db.scalar(
                select(t.libraries.c.epoch).where(t.libraries.c.id == user["library_id"])
            ):
                raise HTTPException(409)
            if len(ordered) > body.limit:
                result["coverage"]["more_cues"] = True
                result["coverage"]["complete_for_indexed_scope"] = False
                result["state"] = "partial"
            by_id = {c["id"]: c for c in result["citations"]}
            result["items"] = ordered[: body.limit]
            result["citations"] = [by_id[hit["id"]] for hit in result["items"]]
        return result
    # Quoted text stays literal for citations. Independently look for the
    # described image, including when the cue lookup cannot answer a question.
    exact = lookup.kind in ("exact", "question")
    description = lookup.visual or (lookup.text if exact else body.query).strip()
    sparse = lookup.kind == "unsupported" and plan(body.query, "all").tool in ("caption", "hybrid")
    ranked = await multimodal(
        Related(query=description[:160], language=filters.language),
        user,
        db,
        visual_prompt=description if len(description) > 160 else None,
        video_ids=filters.video_ids,
        channels=("frame",) if exact else filters.channels,
        literal=result["items"],
        **({"sparse_query": body.query} if sparse else {}),
        limit=body.limit,
        require_overlap=bool(lookup.visual),
        progress=report,
        subject=subject,
        capture=capture,
        use_reranker=body.rerank,
        for_review=for_review,
        pageable=not for_review,
        individual_frames=body.individual_frames and body.mode == "fast",
    )
    if not lookup.visual and len(result["items"]) > body.limit:
        result["coverage"]["more_cues"] = True
        for field in ("items", "citations"):
            result[field] = result[field][: body.limit]
        result["coverage"]["complete_for_indexed_scope"] = False
        result["state"] = "partial"
        if result.get("answer") and "partial" not in result["answer"]["limitations"]:
            result["answer"]["limitations"].append("partial")
    if subject and subject.quoted and not ranked.get("person"):
        raise HTTPException(422, "Use a reviewed voice label with a quoted phrase")
    if ranked.get("person"):
        # A caption mentioning names cannot fulfill a request to see or hear them.
        if ranked["person"]["required"] or lookup.kind == "unsupported":
            result.update(
                items=[],
                citations=[],
                answer=None,
                state="complete",
                coverage={"complete_for_indexed_scope": True},
            )
        if ranked["has_more"]:
            result["state"] = "partial"
            result["coverage"]["complete_for_indexed_scope"] = False
    if lookup.visual:
        ranked["constrained"] = True
        keep = [row["cue_id"] for row in ranked["items"]]
        for key in ("items", "citations"):
            records = {str(record["id"]): record for record in result[key]}
            result[key] = [records[k] for k in keep]
        if ranked.get("has_more"):
            result["coverage"]["complete_for_indexed_scope"] = False
            result["state"] = "partial"
    ranked["query_shortened"] = False
    preferred = ranked.get("preferred_channels")
    if lookup.kind == "terms" and preferred and "keyword" not in preferred:
        # Keep literal cue cards consistent with their fused equivalents.
        # A caption mentioning a requested sight or sound is a suggestion.
        for hit in result["items"]:
            hit["explanation"]["confidence"] = 1
    named = ranked.pop("named_clips", None)
    result["retrieval"] = ranked
    if not filters.channels and not for_review:
        if (
            named
            and named["items"]
            and not ranked["query_shortened"]
            and not (ranked.get("person") or {}).get("required")
        ):
            result["named_clips"] = named
        if not ranked.get("person"):
            report("overlap")
            await overlap_clips(db, user, result, filters.language, include_visual=not exact)
    if (
        ranked["missing"]
        or ranked.get("limited_channels")
        or (ranked["visual"] or {}).get("unindexed_video_count")
    ):
        result["coverage"]["complete_for_indexed_scope"] = False
        if result["state"] == "complete":
            result["state"] = "partial"
    return result


def empty_transcript(body, user, generation):
    return {
        "items": [],
        "citations": [],
        "run_id": uuid4(),
        "mode": body.mode,
        "state": "complete",
        "snapshot": generation,
        "epoch": str(user["epoch"]),
        "coverage": {"complete_for_indexed_scope": True},
        "next_cursor": None,
        "answer": None,
    }


@tracked
async def transcript_matches(body, user, db, lookup, *, all_terms=False):
    generation = await snapshot(db, user)
    if lookup.kind == "unsupported":
        return {
            "items": [],
            "citations": [],
            "run_id": uuid4(),
            "mode": body.mode,
            "state": "insufficient_evidence",
            "snapshot": generation,
            "epoch": str(user["epoch"]),
            "coverage": {"complete_for_indexed_scope": False},
            "next_cursor": None,
            "answer": {"state": "insufficient", "claims": [], "limitations": ["subtitle_only"]},
        }
    query = lookup.text
    if body.filters.channels and "subtitle" not in body.filters.channels:
        return empty_transcript(body, user, generation)
    quoted = lookup.kind in ("exact", "question")
    edits = latest_edits(user)
    excerpt = func.coalesce(edits.c.text, o.text)
    if quoted:
        test, quality = excerpt.contains(query, autoescape=True), literal(1.0)
    else:
        test, quality = term_match(excerpt, query)
    grade = quality.label("term_grade")
    sql = (
        select(
            o.id,
            o.revision_id,
            o.start_ms,
            o.end_ms,
            o.language,
            o.channel,
            o.uncertainty,
            o.provider_key,
            o.provenance,
            excerpt.label("excerpt"),
            grade,
            func.coalesce(edits.c.new_revision, 0).label("edit_version"),
            v.id.label("video_id"),
            v.title,
            t.links.c.segment_id,
        )
        .join(t.publications, pub.partition_id == o.partition_id)
        .join(t.revisions, r.id == o.revision_id)
        .join(t.sources, v.id == r.video_id)
        .join(t.links, t.links.c.observation_id == o.id)
        .outerjoin(edits, edits.c.target_ref == o.id)
        .where(
            latest_revision(user),
            within(t.observations, user),
            within(t.publications, user),
            within(t.links, user),
            pub.generation_id == generation,
            o.channel == "subtitle",
            test,
        )
    )
    filters = body.filters
    if filters.video_ids:
        sql = sql.where(v.id.in_(filters.video_ids))
    if filters.channels:
        sql = sql.where(o.channel.in_(filters.channels))
    if filters.language:
        sql = sql.where(o.language == filters.language)
    items: list[dict] = []
    citations: list[dict] = []
    partial = False
    exhaustive = body.mode == "exhaustive"
    score_all = body.rerank and exhaustive and lookup.kind == "terms"
    count = 0
    best: list[tuple[dict, dict]] = []

    async def score_batch():
        # Compare the same evidence tier first across windows. Preserve SQL order on ties.
        ranked = await rerank.rerank(query, items, language=filters.language, limit=body.limit)
        by_id = {c["id"]: c for c in citations}
        for hit in ranked:
            hit["explanation"]["rerank"]["prior"] += count - len(items)
            best.append((hit, by_id[hit["id"]]))
        best.sort(
            key=lambda pair: (
                -pair[0]["explanation"]["confidence"],
                -pair[0]["explanation"]["rerank"]["score"],
            )
        )
        del best[body.limit :]
        items.clear()
        citations.clear()

    # Rank before truncation. A better occurrence can be in a much older recording.
    ordered = sql.order_by(grade.desc(), t.sources.c.created_at.desc(), v.id, o.start_ms, o.id)
    async with aclosing(approved_hits(db, user, ordered, generation)) as hits:
        async for row in hits:
            count += 1
            if not lookup.visual and not all_terms and count > body.limit:
                partial = True
                if not exhaustive:
                    break
                if not score_all:
                    continue
            base = {"video_id": row.video_id, "revision_id": row.revision_id}
            span = {"start_ms": row.start_ms, "end_ms": row.end_ms}
            items.append(
                dict(
                    **base,
                    **span,
                    id=row.id,
                    segment_id=row.segment_id,
                    excerpt=row.excerpt,
                    edited=row.edit_version > 0,
                    title=row.title,
                    language=row.language,
                    channel=row.channel,
                    score=row.term_grade,
                    explanation=explain.direct(
                        "paired" if lookup.visual else "exact" if quoted else "terms",
                        term_grade=row.term_grade,
                    ),
                    timing_level="cue",
                    citation_ids=[row.id],
                )
            )
            citations.append(
                dict(
                    **base,
                    span=span,
                    id=row.id,
                    generation_id=generation,
                    observation_ids=[row.id],
                    uncertainty_ms=row.uncertainty,
                    method=row.provider_key,
                    channel=row.channel,
                    verification_state="reviewed_edit"
                    if row.edit_version
                    else "automatic_transcript"
                    if row.provenance == "asr"
                    else "supplied_text",
                )
            )
            if score_all and len(items) == rerank.window_size():
                await score_batch()
    if score_all:
        if items:
            await score_batch()
        items = [hit for hit, _ in best]
        citations = [citation for _, citation in best]
    # Extract only from the exact, authorized result set for this request.
    answer = None
    if lookup.kind == "question":
        answer = {
            "state": "supported" if items else "insufficient",
            "claims": [
                {"text": hit["excerpt"], "citation_ids": hit["citation_ids"]} for hit in items[:1]
            ],
            "limitations": ["cue_timing", *(["partial"] if partial else [])],
        }
    return {
        "answer": answer,
        "items": items,
        "citations": citations,
        "run_id": uuid4(),
        "state": "partial" if partial else "complete",
        "mode": body.mode,
        "snapshot": generation,
        "epoch": str(user["epoch"]),
        "next_cursor": None,
        "coverage": {
            "complete_for_indexed_scope": not partial,
            "more_cues": partial,
            **({"matching_cues": count} if exhaustive else {}),
        },
    }


@library.get("/videos/{video_id}/window")
async def window(
    video_id: UUID,
    start_ms: int = 0,
    end_ms: int | None = None,
    user=Depends(require("read")),
    db=Depends(transaction),
):
    if start_ms < 0 or (end_ms is not None and not 0 < end_ms - start_ms <= 60000):
        raise HTTPException(422)
    generation = await snapshot(db, user)
    rev = await db.scalar(select(r.id).where(latest_revision(user), r.video_id == video_id))
    if (
        not rev
        or not generation
        or not await decide(db, user, rev, "search", generation, user["epoch"])
    ):
        raise HTTPException(404)
    rows = await db.execute(
        select(
            o.id,
            o.start_ms,
            o.end_ms,
            projected_text().label("text"),
            projected_revision().label("version"),
            o.language,
            o.provenance,
        )
        .join(t.publications, pub.partition_id == o.partition_id)
        .where(
            pub.generation_id == generation,
            o.revision_id == rev,
            o.end_ms > start_ms,
            o.start_ms < end_ms if end_ms is not None else true(),
        )
        .order_by(o.start_ms, o.id)
    )
    return {"items": rows.mappings().all(), "snapshot": generation, "epoch": str(user["epoch"])}
