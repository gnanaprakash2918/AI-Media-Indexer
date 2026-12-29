"""Local corrective retrieval. Evidence is re-read under current policy before delivery."""

import asyncio
import base64
import io
import logging
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from types import ModuleType
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from pydantic import Field, TypeAdapter
from sqlalchemy import and_, select

from indexer.api.deps import current, library, require, transaction, within
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.domain.types import Contract
from indexer.media.decode import frames
from indexer.policy.tracks import permitted
from indexer.providers import grounding
from indexer.providers.local import image_space
from indexer.providers.prompts import action_v1, motion_v2, pair_v1
from indexer.search import explain
from indexer.search.agent import (
    Plan,
    Scope,
    clean,
    evaluate,
    evaluate_action,
    interpreted_plan,
    needs_clarification,
    plan,
    retry_terms,
    revise,
    shortlist,
)
from indexer.search.cues import projected_revision, projected_text
from indexer.search.hybrid import valid_window
from indexer.search.intent import SOUND, media_intent
from indexer.search.nearby import Nearby
from indexer.search.parse import Lookup, parse_subtitles
from indexer.search.people import Person
from indexer.search.sources import snapshot
from indexer.search.timeline import timelines
from indexer.search.track_queries import attach_tracks, matches, published
from indexer.telemetry import emit, tracked

from . import search_pages as pages
from . import track_labels as labels
from .review import playback_path
from .search import (
    Filters,
    Search,
    compare_leaders,
    media_matches,
    planned_query,
    transcript_matches,
)
from .search_contracts import AgentResult
from .sequence import Sequence, Step, sequence
from .similar import Related, multimodal, reviewed, reviewed_subject, sampled_frame
from .tracks import query_matches, track_query


class Anchor(Contract):
    video_id: UUID
    cue_id: UUID
    version: int = Field(ge=0, strict=True)
    direction: Literal["next", "previous"]


class Question(Contract):
    question: str = Field(min_length=1, max_length=4096)
    scope: Scope = "all"
    video_id: UUID | None = None
    anchor: Anchor | None = None


class PlannedQuestion(Question):
    """Internal decisions shared by Ask AI and Accurate search."""

    capture: Callable | None

    def asks_for_sound(self, intent: str) -> bool:
        return intent == "hybrid" and bool(self.media_plan().focus & SOUND)

    @property
    def single_channel(self):
        return self.capture.single_channel if isinstance(self.capture, Nearby) else None

    def media_plan(self):
        return media_intent(
            self.question, self.capture.routing if isinstance(self.capture, Nearby) else None
        )


class SearchQuestion(PlannedQuestion):
    """Internal options fixed by the main search request, never by a rewrite."""

    language: str | None
    subject: Person | None
    progress: Callable[[str], None]
    limit: int
    rerank: bool
    scene_kind: Literal["motion", "appearance", "other"] | None = None


def report(body, stage):
    if isinstance(body, SearchQuestion):
        body.progress(stage)


_public_result = TypeAdapter(AgentResult)


async def has_named_track(db, user, subject, ids):
    if subject.quoted:
        return True
    for kind in ("face", "voice"):
        found = await matches(
            db, user, kind, video_ids=ids, event_terms=[subject.label.lower()], limit=1
        )
        if found["items"]:
            return True
    return False


def visual_results(result: AgentResult, limit: int):
    """Keep inspected matches separate from suggestions and explicit rejections."""
    answer = result["answer"]
    verified, unchecked, declined = [], [], []
    for hit in result["items"]:
        if hit["channel"] != "frame" or hit.get("score", 0) <= 0:
            continue
        reason = hit["explanation"]["reason"]
        if answer and reason in ("verified_image", "verified_motion"):
            verified.append(hit)
        elif reason == "declined":
            declined.append(hit)
        else:
            unchecked.append(hit)
    if answer:
        verified.sort(key=lambda hit: hit["reference"] != answer["citation"])
        if not verified or verified[0]["reference"] != answer["citation"]:
            raise HTTPException(409)
        answer["citation"] = 1
    elif declined or not unchecked or any(s["tool"] == "verify" for s in result["steps"]):
        result["state"] = "insufficient"
    # If no clip passed, leave uninspected suggestions directly playable.
    # An explicitly rejected frame can only appear in the review list.
    page = (verified + unchecked + declined)[:limit]
    for i, hit in enumerate(page, 1):
        hit["reference"] = i
    count = len(verified or unchecked)
    result["items"] = page[:count]
    if page[count:]:
        result["alternatives"] = page[count:]


async def accurate_search(body, request, user, db, progress, subject, capture=None):
    """Share the bounded agent loop without exposing its internal evidence handles."""
    from uuid import uuid4

    filters = body.filters
    question = SearchQuestion(
        question=body.query,
        video_id=filters.video_ids[0] if filters.video_ids else None,
        language=filters.language,
        subject=subject,
        progress=progress,
        limit=body.limit,
        capture=capture,
        scene_kind=capture.kind if isinstance(capture, Nearby) else None,
        rerank=body.rerank,
    )
    reviewed_result = await ask(question, request, user, db)
    # Apply the same allowlist as
    # /agent/query before anything reaches the event stream or result cache.
    result = _public_result.validate_python(reviewed_result)
    candidates = result["items"]
    answer = result["answer"]
    if result["strategy"] == "visual":
        visual_results(result, body.limit)
    elif answer:
        cited = next(hit for hit in result["items"] if hit["reference"] == answer["citation"])
        others = [
            hit
            for hit in result["items"]
            if hit is not cited and hit["explanation"]["reason"] == "verified_pair"
        ]
        result["items"] = [cited, *others][: body.limit]
        for i, hit in enumerate(result["items"], 1):
            hit["reference"] = i
        answer["citation"] = 1
    else:
        verified = any(s["tool"] == "verify" for s in result["steps"])
        result["items"] = [
            hit
            for hit in result["items"]
            if hit["explanation"]["confidence"] > 0
            and (
                not verified
                or hit["explanation"]["reason"] in ("compound_motion", "compound_visual")
            )
        ][: body.limit]
        if not result["items"]:
            result["state"] = "insufficient"
    if result["strategy"] in ("hybrid", "caption", "paired"):
        # The citation determines the answer, not which other clips can be
        # inspected. Retain only public, reauthorized evidence from this run.
        primary = {id(h) for h in result["items"]}
        others = [h for h in candidates if id(h) not in primary]
        remaining = body.limit - len(primary)
        if others and remaining:
            result["alternatives"] = others[:remaining]
        for i, hit in enumerate(result["items"] + result.get("alternatives", []), 1):
            hit["reference"] = i
        if len(others) > remaining and "limited" not in result["limitations"]:
            result["limitations"].append("limited")
    progress("agent_done")
    return {
        "items": [],
        "citations": [],
        "answer": None,
        "agent": result,
        "state": "partial" if result["limitations"] else "complete",
        "epoch": str(user["epoch"]),
        "run_id": uuid4(),
        "mode": body.mode,
    }


def row(hit, channel, **kwargs):
    return {key: hit[key] for key in ("video_id", "title", "start_ms", "end_ms")} | {
        "channel": channel,
        "explanation": hit["explanation"],
        "_supports": [
            (kind, signal)
            for kind, match in hit.get("matches", {}).items()
            for signal in match.get("faces", [match])
            if signal.get("fragment_id")
        ],
        **kwargs,
    }


def frame_image(media, ms, box=None):
    """Decode the indexed tick, never a neighboring picture."""
    with (
        playback_path(media) as path,
        closing(
            frames(path, ms, min(media.duration_ms, ms + 1), allowed=(0, media.duration_ms))
        ) as iterator,
    ):
        sample = next(iterator, None)
        if not sample or int(sample[0]) != ms:
            return None
        return encode_frame(sample[1], box)


def encode_frame(frame, box=None):
    pic = frame.to_image()
    if frame.rotation:
        pic = pic.rotate(frame.rotation, expand=True)
    pic.thumbnail((512, 512))
    if box:
        from PIL import ImageDraw

        w, h = pic.size
        draw = ImageDraw.Draw(pic)
        for x, y, r, b in box if len(box) == 2 else [box]:
            draw.rectangle((x * w, y * h, r * w, b * h), outline="#ff00fa", width=2)
    out = io.BytesIO()
    pic.save(out, format="JPEG", quality=91)
    return base64.b64encode(out.getvalue()).decode()


def uniform_ticks(ms, start, end, video):
    # The clip encoder consumes four images at 1 fps. The generative verifier
    # accepts a shorter three-frame sequence within a measured shot.
    count = 4 if video else 3
    gap = 1000 if video else max(100, min(600, (end - start) // 4))
    positions = sorted(range(count), key=lambda index: abs(2 * index - (count - 1)))
    first = next(
        (
            tick
            for i in positions
            if start <= (tick := ms - i * gap) and tick + (count - 1) * gap < end
        ),
        None,
    )
    if first is None:
        return []
    return [first + i * gap for i in range(count)]


def motion_images(media, ms, span=None, *, video=False, indexed=None):
    """Decode the exact inspected ticks or use the regular cadence for sparse events."""
    duration = media.duration_ms
    start, end = span or (0, duration)
    if not 0 <= start <= ms < end <= duration:
        return []
    if indexed is not None:
        if video or not span or not valid_window(indexed, ms, span):
            return []
        targets = indexed
    else:
        targets = uniform_ticks(ms, start, end, video)
    if not targets:
        return []
    stop = min(end, targets[-1] + (1 if indexed is not None else 101))
    pictures: list[str] = []
    with (
        playback_path(media) as path,
        closing(frames(path, targets[0], stop, allowed=(0, duration))) as stream,
    ):
        for tick, frame in stream:
            target = targets[len(pictures)]
            if tick < target:
                continue
            if int(tick) - target > (0 if indexed is not None or target == ms else 100):
                return []
            pictures.append(encode_frame(frame))
            if len(pictures) == len(targets):
                return pictures
    return []


def cue_query(user, generation, rev):
    o, p = t.observations.c, t.publications.c
    return (
        select(
            o.id,
            o.start_ms,
            o.end_ms,
            projected_text().label("excerpt"),
            projected_revision().label("version"),
            o.provenance,
            o.language,
        )
        .join(t.publications, p.partition_id == o.partition_id)
        .where(
            within(t.observations, user),
            within(t.publications, user),
            o.channel == "subtitle",
            p.generation_id == generation,
            o.revision_id.in_(rev) if isinstance(rev, tuple) else o.revision_id == rev,
        )
    )


async def neighbor(db, user, generation, anchor):
    media = await reviewed(db, user, anchor.video_id)
    if not await permitted(db, user, media.revision_id):
        raise HTTPException(404)
    query = cue_query(user, generation, media.revision_id)
    o = t.observations.c
    source = (await db.execute(query.where(o.id == anchor.cue_id))).first()
    if not source or source.version != anchor.version:
        raise HTTPException(409)
    if anchor.direction == "next":
        query = query.where(o.start_ms >= source.end_ms).order_by(o.start_ms, o.id)
    else:
        query = query.where(o.end_ms <= source.start_ms).order_by(o.end_ms.desc(), o.id)
    target = (await db.execute(query.limit(1))).first()
    if not target:
        return []
    title = await db.scalar(
        select(t.sources.c.title).where(within(t.sources, user), t.sources.c.id == anchor.video_id)
    )
    return [
        {
            "video_id": anchor.video_id,
            "title": title,
            "channel": "subtitle",
            "explanation": explain.direct("neighbor"),
            "cue_id": target.id,
            "start_ms": target.start_ms,
            "end_ms": target.end_ms,
        }
    ]


def visual_candidates(result, *, motion=False):
    """Start with Fast's ranked frame evidence, then fill gaps from the frame index."""
    visual = result.get("visual") or {}
    hits = {}
    for item in result["items"]:
        frame = item["matches"].get("frame")
        if not frame or frame["score"] <= 0:
            continue
        key = item["video_id"], frame["at"]
        if key in hits:
            continue
        hit = row(item, "frame", frame_ms=frame["at"], score=frame["score"])
        for field in ("clip_start_ms", "match_end_ms"):
            if field in item:
                hit[field] = item[field]
        if item.get("cue_id"):
            hit["_paired_cue"] = (UUID(item["cue_id"]), item["excerpt"])
        # Caption or label agreement by itself cannot confirm a visual action.
        hit["explanation"] = {**hit["explanation"], "confidence": 1}
        hits[key] = hit
    fused = set(hits)
    for item in visual.get("items", []):
        key = item["video_id"], item["start_ms"]
        if item["score"] > 0 and key not in hits:
            hits[key] = frame_candidate(item)
    review = result.get("_review")
    if not review or not hits:
        return list(hits.values())
    budget = settings.visual_review_budget
    # Inspect a larger shortlist with existing dot products only. The number
    # of clips handed to the verifier and its time limit remain unchanged.
    choices = [
        (next(iter(hits)), None),
        *review.choose(hits, budget * 3 if motion else budget, fused),
    ]
    windows: dict[tuple[UUID, int], tuple[int, ...]] = {}
    if motion:
        choices, windows = review.inspect(choices, hits)
    priority: dict[tuple[UUID, int], None] = {}
    for key, peak in choices[:budget]:
        if key not in hits:
            assert peak is not None
            frame = sampled_frame(peak.video, peak.title, peak.duration, peak.at, peak.score)
            hits[key] = frame_candidate(dict(frame, explanation=explain.similarity(frame)))
        priority[key] = None
    for (video, tick), hit in hits.items():
        if scene := review.locate(video, tick):
            hit["_event"] = (scene.start, scene.end)
            if (video, tick) in windows:
                hit["_inspection"] = windows[video, tick]
    return [hits[key] for key in priority] + [
        hit for key, hit in hits.items() if key not in priority
    ]


def frame_candidate(hit):
    return row(
        hit,
        "frame",
        clip_start_ms=hit["clip_start_ms"],
        match_end_ms=hit["match_end_ms"],
        frame_ms=hit["start_ms"],
        score=hit["score"],
    )


async def ranked_visual(db, request, user, body, query):
    report(body, "agent_retrieve")
    search = Search(
        query=query,
        mode="accurate",
        limit=body.limit,
        rerank=body.rerank,
        filters=Filters(
            video_ids=(body.video_id,) if body.video_id else (), language=body.language
        ),
    )
    result = await media_matches(
        search,
        user,
        db,
        Lookup("terms", query),
        body.subject,
        body.progress,
        **({"capture": body.capture} if body.capture else {}),
        for_review=True,
    )
    await compare_leaders(
        search, result, request, user, db, lambda: report(body, "rerank"), body.capture
    )
    ranked = result["retrieval"]
    return visual_candidates(ranked, motion=body.scene_kind == "motion"), coverage_gaps(ranked)


def coverage_gaps(result):
    missing = set(result["missing"])
    if result.get("limited_channels") or result.get("more_screen_text") or result.get("has_more"):
        missing.add("limited")
    if (result.get("visual") or {}).get("unindexed_video_count"):
        missing.add("unindexed")
    return missing


@tracked
async def retrieve(db, user, body, action, query, generation):
    ids = (body.video_id,) if body.video_id else ()
    language = body.language if isinstance(body, SearchQuestion) else None
    progress = body.progress if isinstance(body, SearchQuestion) else None
    report(body, "agent_retrieve")
    missing: set[str] = set()
    if body.anchor:
        return await neighbor(db, user, generation, body.anchor), missing
    if action.subject and action.subject.resolved_face:
        # Only frame hits within a matching appearance can reach verification.
        # The original scene may independently produce nearby review suggestions.
        main = isinstance(body, SearchQuestion)
        result = await multimodal(
            Related(query=body.question.strip()[:160], language=language),
            user,
            db,
            subject=action.subject,
            video_ids=ids,
            limit=max(9, body.limit) if main else 9,
            progress=progress,
            capture=body.capture if isinstance(body, PlannedQuestion) else None,
            use_reranker=not main or body.rerank,
            for_review=True,
        )
        hits = visual_candidates(result)
        for hit in hits:
            hit["label"] = next(s["text"] for kind, s in hit["_supports"] if kind == "face")
            # The exact label is a filter, never a 100% motion score.
            hit["explanation"].setdefault("match_score", round(hit["score"], 6))
        return hits, coverage_gaps(result)
    if action.tool == "track":
        parsed = track_query(action.query)
        if not parsed:
            subject = action.subject
            if not subject:
                return [], {"clarify"}
            if query != action.query:
                subject = replace(subject, visual=query)
            result = await multimodal(
                Related(query=(subject.visual or query)[:160], language=language),
                user,
                db,
                video_ids=ids,
                subject=subject,
                limit=9,
                for_review=isinstance(body, SearchQuestion),
                use_reranker=not isinstance(body, SearchQuestion) or body.rerank,
                progress=progress,
                capture=body.capture
                if isinstance(body, PlannedQuestion) and query == action.query
                else None,
            )
            missing.update(result["missing"])
            if result.get("limited_channels") or result["has_more"]:
                missing.add("limited")
            if not result["items"] and not (result.get("person") or {}).get("channels"):
                missing.add("labels")
            # Keep every supporting track on the same interval. A named
            # speaker or joint request cannot retry as anonymous captions.
            rows = []
            for hit in result["items"]:
                kind = "face" if "face" in hit["matches"] else "voice"
                rows.append(
                    row(
                        hit,
                        kind,
                        label=hit["matches"][kind]["text"],
                        **(
                            {"_paired_cue": (UUID(hit["cue_id"]), hit["excerpt"])}
                            if subject.topic
                            else {}
                        ),
                        **(
                            {"frame_ms": hit["matches"]["frame"]["at"]}
                            if "frame" in hit["matches"]
                            else {}
                        ),
                    )
                )
            return rows, missing
        kind, selector, words = parsed
        page = await query_matches(
            db,
            user,
            kind,
            selector=selector,
            words=words,
            video_ids=ids,
            limit=10,
            exact_name=isinstance(selector, str) and kind not in ("ocr", "object", "sound"),
        )
        if page["more"]:
            missing.add("limited")
        return [
            row(
                item,
                item["kind"],
                label=item["label"],
                fragment_id=item["fragment_id"],
                **(
                    {
                        "track_id": item["id"],
                        "group_id": item["group_id"],
                        "original": item["original"],
                    }
                    if item["kind"] in ("face", "voice")
                    else {}
                ),
            )
            for item in page["items"]
        ], missing
    if action.tool == "sequence":
        request = Sequence(
            first=Step(channel="subtitle", query=query),
            then=Step(channel="subtitle", query=action.then),
            video_id=body.video_id,
        )
        result = await sequence(request, user, db)
        if result["partial"]:
            missing.add("limited")
        return [
            row(
                hit,
                "sequence",
                first=hit["first"],
                then=hit["then"],
                clip_start_ms=hit["clip_start_ms"],
                match_end_ms=hit["match_end_ms"],
            )
            for hit in result["items"]
        ], missing
    intent = action.tool
    audio_search = isinstance(body, PlannedQuestion) and body.asks_for_sound(intent)
    single = body.single_channel if isinstance(body, PlannedQuestion) else None
    if audio_search and len(body.question.strip()) <= 160:
        query = body.question.strip()
    exact = intent in ("literal", "paired")
    literal = []
    if intent != "visual" and single not in ("ocr", "sound"):
        batch = await transcript_matches(
            Search(
                query=action.phrase or query,
                filters=Filters(video_ids=ids, language=language),
                limit=32,
            ),
            user,
            db,
            # Like Fast, score every exact caption overlap before applying the
            # shortlist. An early transcript page cannot predict the best frame.
            Lookup(
                "exact" if exact else "terms",
                action.phrase or query,
                query if intent == "paired" else None,
            ),
        )
        literal = batch["items"]
        if batch["state"] == "partial":
            missing.add("limited")
    lines = [
        row(hit, "subtitle", cue_id=hit["id"], literal=True, excerpt=hit["excerpt"])
        for hit in literal
    ]
    if intent == "literal":
        return lines, missing
    channels = {"caption": ("subtitle",), "paired": ("frame",), "visual": ("frame",)}.get(
        intent, ()
    )
    result = await multimodal(
        Related(query=query[:160], language=language),
        user,
        db,
        video_ids=ids,
        channels=channels,
        literal=literal,
        **(
            {"sparse_query": body.question if query == action.query else query}
            if intent in ("caption", "hybrid")
            and single is None
            and not audio_search
            and parse_subtitles(body.question).kind == "unsupported"
            else {}
        ),
        limit=24,
        require_overlap=intent == "paired",
        capture=body.capture
        if isinstance(body, PlannedQuestion) and query == action.query
        else None,
        for_review=intent == "visual" and isinstance(body, SearchQuestion),
        use_reranker=not isinstance(body, SearchQuestion) or body.rerank,
        **({"visual_prompt": query} if len(query) > 160 and intent in ("visual", "paired") else {}),
        progress=progress,
    )
    missing.update(coverage_gaps(result))
    if intent == "visual" and result.get("_review"):
        return visual_candidates(result, motion=body.scene_kind == "motion"), missing
    visual = result["visual"] or {}
    ranked = []
    exact_text = {str(hit["id"]): hit["excerpt"] for hit in literal}
    for item in result["items"]:
        evidence = item["matches"]
        if audio_search and (signal := evidence.get("sound")) and signal.get("fragment_id"):
            # The enclosing cue may start earlier and end much later than the sound.
            ranked.append(
                row(
                    item,
                    "sound",
                    fragment_id=signal["fragment_id"],
                    label=signal["text"],
                    start_ms=signal["at"],
                    end_ms=signal["end_ms"],
                )
            )
            continue
        if item.get("cue_id"):
            if intent == "paired" and "frame" in evidence:
                ranked.append(
                    row(
                        item,
                        "paired",
                        cue_id=UUID(item["cue_id"]),
                        frame_ms=evidence["frame"]["at"],
                        excerpt=exact_text[str(item["cue_id"])],
                    )
                )
            elif intent != "paired":
                ranked.append(
                    row(
                        item,
                        "subtitle",
                        cue_id=UUID(item["cue_id"]),
                        literal="keyword" in evidence,
                        excerpt=item["excerpt"],
                    )
                )
        elif "ocr" in evidence and intent == "hybrid":
            ranked.append(
                row(
                    item,
                    "ocr",
                    fragment_id=UUID(item["id"].split("/")[-1]),
                    label=evidence["ocr"]["text"],
                )
            )
        elif intent == "hybrid":
            for kind, signal in evidence.items():
                if signal.get("fragment_id"):
                    ranked.append(
                        row(
                            item,
                            kind,
                            fragment_id=signal["fragment_id"],
                            label=signal["text"],
                            start_ms=signal["at"],
                            end_ms=signal["end_ms"],
                        )
                    )
                    break
    if intent == "paired":
        return ranked, missing
    if single == "ocr":
        return [hit for hit in ranked if hit["channel"] == "ocr"], missing
    if audio_search:
        sounds = [hit for hit in ranked if hit["channel"] == "sound"]
        if sounds:
            return shortlist([sounds], limit=len(sounds)), missing
        missing.add("sound")
        if single == "sound":
            return [], missing
    if single == "subtitle" and intent == "caption" and ranked:
        # Literal matches have already competed in the model's passage list.
        return shortlist([ranked], limit=12), missing
    pictures = [frame_candidate(hit) for hit in visual.get("items", [])[:12]]
    return shortlist(
        [ranked, lines, pictures],
        limit=12,
        origins=("combined", "terms", "frames"),
        weights=(
            body.media_plan() if isinstance(body, PlannedQuestion) else media_intent(body.question)
        ).retrieval_weights(),
    ), missing


@tracked
async def hydrate(db, user, generation, hits, body, *, recheck=False, retry=False):
    sources = {}
    for hit in hits:
        video = hit["video_id"]
        if body.video_id and body.video_id != video:
            raise HTTPException(404)
        if video not in sources:
            media = await reviewed(db, user, video)
            if not await permitted(db, user, media.revision_id):
                raise HTTPException(404)
            sources[video] = media
        media = sources[video]
        rev = media.revision_id
        if hit.get("revision_id", rev) != rev:
            raise HTTPException(409)
        hit["revision_id"] = rev
        if "_paired_cue" in hit:
            # A supporting cue may be longer, but must still cover the entire clip.
            cue_id, excerpt = hit["_paired_cue"]
            cue = (
                await db.execute(
                    cue_query(user, generation, rev).where(t.observations.c.id == cue_id)
                )
            ).first()
            if (
                not cue
                or cue.excerpt != excerpt
                or cue.start_ms > hit["start_ms"]
                or cue.end_ms < hit["end_ms"]
                or (recheck and hit["_paired_version"] != cue.version)
            ):
                raise HTTPException(409)
            hit["_paired_version"] = cue.version
        if hit.get("cue_id"):
            c = (
                await db.execute(
                    cue_query(user, generation, rev).where(t.observations.c.id == hit["cue_id"])
                )
            ).first()
            if (
                not c
                or hit["start_ms"] != c.start_ms
                or hit["end_ms"] != c.end_ms
                or hit.get("excerpt", c.excerpt) != c.excerpt
                or (recheck and hit["version"] != c.version)
            ):
                raise HTTPException(409)
            hit.update(
                excerpt=c.excerpt,
                version=c.version,
                language=c.language,
                source="reviewed" if c.version else c.provenance,
            )
        if hit["channel"] == "sequence":
            for event in (hit["first"], hit["then"]):
                if not await db.scalar(
                    cue_query(user, generation, rev)
                    .where(
                        t.observations.c.start_ms == event["at"], projected_text() == event["label"]
                    )
                    .limit(1)
                ):
                    raise HTTPException(409)
        if "frame_ms" in hit:
            b = t.frame_batches.c
            ms = hit["frame_ms"]
            if not hit["start_ms"] <= ms < hit["end_ms"]:
                raise HTTPException(409)
            ticks = hit.get("_inspection", (ms,))
            if "_inspection" in hit and (
                "_event" not in hit or not valid_window(ticks, ms, hit["_event"])
            ):
                raise HTTPException(409)
            # The three views can be in different batches. Recheck all of
            # them for this revision in one database round trip.
            batches = select(b.id).where(
                within(t.frame_batches, user),
                b.revision_id == rev,
                b.space == image_space(),
            )
            present = [batches.where(b.times_ms.contains([tick])).exists() for tick in ticks]
            if not await db.scalar(select(and_(*present))):
                raise HTTPException(409)
        for kind, signal in hit.get("_supports", []):
            f = t.fragments.c
            if signal["fragment_id"] == hit.get("fragment_id"):
                continue
            statement = (
                published(user, rev, kind)
                .join(t.fragments, f.track_id == t.tracks.c.id)
                .where(
                    within(t.fragments, user),
                    f.id == signal["fragment_id"],
                    f.start_ms == signal["at"],
                    f.end_ms == signal["end_ms"],
                    t.tracks.c.label == signal["text"],
                    t.tracks.c.state != "uncertain",
                )
            )
            if not await permitted(db, user, rev, kind) or not await db.scalar(statement):
                raise HTTPException(409)
        if hit.get("fragment_id"):
            kind = hit["channel"]
            f = t.fragments.c
            statement = (
                published(user, rev, kind)
                .join(t.fragments, f.track_id == t.tracks.c.id)
                .where(
                    within(t.fragments, user),
                    f.id == hit["fragment_id"],
                    f.start_ms == hit["start_ms"],
                    f.end_ms == hit["end_ms"],
                    t.tracks.c.label == hit["label"],
                )
            )
            if hit.get("track_id"):
                statement = statement.where(
                    t.tracks.c.id == hit["track_id"],
                    labels.group_id(user) == str(hit["group_id"]),
                    labels.original(user) == hit["original"],
                )
            if not await permitted(db, user, rev, kind) or not await db.scalar(statement):
                raise HTTPException(409)
    indexed = [hit for hit in hits if "_event" in hit]
    if indexed:
        current = await timelines(db, user, {hit["revision_id"] for hit in indexed})
        for hit in indexed:
            timeline = current.get(hit["revision_id"])
            scene = timeline.at(hit["frame_ms"]) if timeline else None
            if not scene or (scene.start, scene.end) != hit["_event"]:
                raise HTTPException(409)
    if recheck and not retry and isinstance(body, SearchQuestion):
        report(body, "overlap")
        await attach_tracks(db, user, hits)
    return sources


@tracked
async def marked_inputs(db, user, hits, sources, inspected, motion, *, max_clips=3, subjects=2):
    """Use only ticks observed on every requested face track in one authorized clip."""
    from .compound import observation_times

    entries: list[dict] = []
    d = t.detections.c
    candidates: dict[tuple, tuple[int, dict]] = {}
    for index, hit in enumerate(hits, 1):
        ms = hit.get("frame_ms")
        fragments = tuple(
            signal["fragment_id"] for kind, signal in hit["_supports"] if kind == "face"
        )
        key = (hit["video_id"], ms, fragments)
        if (
            ms is None
            or len(fragments) != subjects
            or len(set(fragments)) != subjects
            or key in inspected
        ):
            continue
        candidates.setdefault(key, (index, hit))
    if not candidates:
        return []
    # A long shared appearance can yield several peaks. Fetch its observations
    # once per pass, keeping the exact source time base for each fragment.
    samples: dict = {frag: {} for _, _, pair in candidates for frag in pair}
    rows = await db.execute(
        select(d.fragment_id, d.pts, d.box).where(
            within(t.detections, user),
            d.fragment_id.in_(list(samples)),
            d.status == "observed",
            d["class"] == "face",
        )
    )
    for fragment, pts, box in rows:
        if fragment in samples:
            samples[fragment][(pts, *box["tb"])] = box["xyxy"]
    for key, (index, hit) in candidates.items():
        if len(entries) >= max_clips:
            break
        inspected.add(key)
        _, ms, fragments = key
        tracks = [samples[fragment] for fragment in fragments]
        boxes = {}
        common = tracks[0].keys() if subjects == 1 else tracks[0].keys() & tracks[1].keys()
        for pts, num, den in common:
            tick = pts * num * 1000 // den
            if hit["start_ms"] <= tick < hit["end_ms"] and abs(ms - tick) <= 1200:
                markers = [track[pts, num, den] for track in tracks]
                boxes[tick] = markers[0] if subjects == 1 else markers
        pictures = []
        for tick in observation_times(boxes, ms, motion):
            try:
                image = await asyncio.to_thread(
                    frame_image, sources[hit["video_id"]], tick, boxes[tick]
                )
            except (OSError, ValueError, PermissionError):
                image = None
            if not image:
                break
            pictures.append(image)
        if len(pictures) == (3 if motion else 1):
            evidence = {"images": pictures} if motion else {"image": pictures[0]}
            entries.append({"id": index, "channel": "frame", **evidence})
    return entries


@tracked
async def inputs(hits, sources, inspected, *, motion=False):
    entries = []
    pictures = 0
    for index, hit in enumerate(hits, 1):
        evidence = {"id": index, "channel": hit["channel"]}
        if "frame_ms" in hit:
            key = hit["video_id"], hit["frame_ms"]
            if key in inspected or pictures >= settings.visual_review_budget:
                continue
            try:
                picture = await asyncio.to_thread(
                    motion_images if motion else frame_image,
                    sources[hit["video_id"]],
                    hit["frame_ms"],
                    *((hit["_event"],) if motion and "_event" in hit else ()),
                    **({"indexed": hit["_inspection"]} if motion and "_inspection" in hit else {}),
                )
            except (OSError, ValueError, PermissionError):
                continue
            if not picture:
                continue
            evidence["images" if motion else "image"] = picture
            pictures += 1
            inspected.add(key)
        if hit.get("excerpt") or hit["channel"] == "ocr":
            text = hit.get("excerpt") or hit["label"]
            if len(text) <= 420:
                evidence["text"] = clean(text)
        if "image" in evidence or "images" in evidence or "text" in evidence:
            entries.append(evidence)
    return entries


class NewGeneration(HTTPException):
    """The index advanced during inference while the actor retained the same policy."""


async def check_actor(db, request, user):
    session = await current(request, db)
    actor = await require("read")(library_id=user["library_id"], session=session, db=db)
    if actor != user:
        raise HTTPException(409)


async def renew(db, request, user, generation):
    await check_actor(db, request, user)
    active = await snapshot(db, user)
    if active is None:
        raise HTTPException(409)
    if active != generation:
        raise NewGeneration(409)


def response(action, steps, missing, hits, *, answer=None, kind=None, citation=None):
    return {
        "strategy": action.tool,
        "steps": steps,
        "limitations": sorted(missing),
        "items": [
            dict(
                item,
                reference=i,
                explanation=explain.final(
                    item,
                    cited=bool(
                        answer
                        and (
                            citation == i
                            or item.get("_verified_pair")
                            or item.get("_verified_visual")
                        )
                    ),
                    literal=action.tool == "literal",
                ),
            )
            for i, item in enumerate(hits, 1)
        ],
        "state": "grounded" if answer else "matches" if hits else "insufficient",
        "answer": {"text": answer, "kind": kind, "citation": citation} if answer else None,
    }


async def run_agent(body, request, user, db, model):
    """Resolve a free-text question against this attempt's authorized snapshot."""
    if isinstance(body, PlannedQuestion) or body.anchor:
        return await execute_question(body, request, user, db, model)
    ids = (body.video_id,) if body.video_id else ()
    channels = {"all": (), "visual": ("frame",), "transcript": ("subtitle",)}[body.scope]
    async with planned_query(
        body.question, ids, request, user, db, channels=channels, model=model
    ) as (fresh, context):
        if context is None:
            action = Plan(tool="clarify", query=body.question)
            return response(action, [{"tool": "plan", "result": "clarify"}], {"verifier"}, [])
        question = (
            PlannedQuestion(**body.model_dump(), capture=context) if context.planned else body
        )
        result = await execute_question(question, request, user, fresh, model)
        if context.planned and not context.decision and "verifier" not in result["limitations"]:
            result["limitations"].append("verifier")
        return result


async def execute_question(body, request, user, db, model):
    from . import compound

    # Leave time in the request budget for rechecking permissions and sources.
    review_deadline = asyncio.get_running_loop().time() + 145
    question = body.question.strip()
    pair_scene = ""
    planned = (
        isinstance(body, PlannedQuestion)
        and isinstance(body.capture, Nearby)
        and body.capture.planned
    )
    if (
        not question
        or body.anchor
        and (body.scope == "visual" or body.video_id != body.anchor.video_id)
    ):
        raise HTTPException(422)
    if not body.anchor and body.scope == "all" and (joint := compound.parse(question)):
        return await compound.ask(db, user, request, body, joint, model)
    if body.anchor:
        expected = (
            "What was said next?"
            if body.anchor.direction == "next"
            else "What was said just before?"
        )
        if question != expected:
            raise HTTPException(422)
        action = Plan(tool="literal", query=question)
    else:
        # Preserve both reviewed names. A keyword rewrite drops the conjunction
        # and a model cannot establish the identities in a similar scene.
        ids = (body.video_id,) if body.video_id else ()
        subject = None
        if isinstance(body, SearchQuestion):
            subject = body.subject
        elif planned:
            subject = body.capture.subject
        elif body.scope == "all":
            subject = await reviewed_subject(db, user, question, ids)
        explicit = track_query(question)
        if subject and subject.pair and not explicit:
            pair_scene = subject.visual
        if planned and not explicit and needs_clarification(question):
            action = Plan(tool="clarify", query=question)
        elif planned and not explicit and not (subject and subject.pair):
            decision = body.capture.decision
            if body.scope == "transcript":
                action = Plan(tool="caption", query=(decision and decision.speech) or question)
            elif body.scope == "visual":
                action = Plan(tool="visual", query=(decision and decision.visual) or question)
            elif subject and not subject.resolved_face:
                action = Plan(tool="track", query=question, subject=subject)
            else:
                action = interpreted_plan(question, decision)
        else:
            action = plan(question, body.scope, bool(explicit or (subject and subject.pair)))
        if subject and subject.pair:
            action = action.model_copy(update={"subject": subject})
        elif subject and subject.resolved_face and not explicit and action.tool != "clarify":
            action = Plan(tool="visual", query=subject.visual, subject=subject)
    steps: list[dict[str, str | int]] = [{"tool": "plan", "result": action.tool}]
    if action.tool == "clarify":
        return response(action, steps, {"clarify"}, [])
    generation = await snapshot(db, user)
    if not generation:
        return response(action, steps, {"empty"}, [])
    kind = (
        body.capture.kind
        if planned
        else body.scene_kind
        if isinstance(body, SearchQuestion)
        else None
    )
    named_motion = bool(action.subject and action.subject.resolved_face)
    scene = (
        action.query
        if named_motion or (planned and action.tool == "visual")
        else pair_scene or (None if planned else action.scene(question))
    )
    visual_search = isinstance(body, SearchQuestion) and action.tool == "visual"
    compare_frames = visual_search and not named_motion and body.rerank and bool(scene)
    if visual_search and not named_motion:
        # Always include all indexed channels on the initial pass. Only the
        # optional image comparison depends on the reranker switch.
        hits, missing = await ranked_visual(
            db, request if compare_frames else None, user, body, action.query
        )
    else:
        hits, missing = await retrieve(db, user, body, action, action.query, generation)
    audio_search = isinstance(body, PlannedQuestion) and body.asks_for_sound(action.tool)
    page_size = (
        body.limit
        if audio_search and isinstance(body, SearchQuestion)
        else max(9, body.limit)
        if visual_search
        else 9
    )
    if len(hits) > (page_size if audio_search else 9):
        missing.add("limited")
    # Keep the requested page available even when the model checks a smaller set.
    hits = hits[:page_size]
    report(body, "agent_sources")
    if compare_frames:
        # The GPU comparison may already have committed the initial transaction.
        # Bind every returned tick to the current revision before decoding it.
        await db.commit()
        async with engine.begin() as fresh:
            await renew(fresh, request, user, generation)
            sources = await hydrate(fresh, user, generation, hits, body)
    else:
        sources = await hydrate(db, user, generation, hits, body)
    steps.append({"tool": "retrieve", "count": len(hits)})
    if audio_search or (isinstance(body, PlannedQuestion) and body.single_channel == "ocr"):
        # Preserve the requested detector intervals and recheck the same labels.
        # A language model cannot turn an incidental caption into an event.
        await renew(db, request, user, generation)
        await hydrate(db, user, generation, hits, body, recheck=True)
        return response(action, steps, missing, hits)
    if body.anchor or action.tool == "literal":
        if action.direction and not body.anchor:
            if len(hits) > 4:
                missing.add("limited")
            adjacent = []
            for hit in hits[:4]:
                anchor = Anchor(
                    video_id=hit["video_id"],
                    cue_id=hit["cue_id"],
                    version=hit["version"],
                    direction=action.direction,
                )
                adjacent.extend(await neighbor(db, user, generation, anchor))
            hits = shortlist([adjacent])
            await hydrate(db, user, generation, hits, body)
            steps.append({"tool": "context", "count": len(hits)})
        await renew(db, request, user, generation)
        await hydrate(db, user, generation, hits, body, recheck=True)
        return response(
            action,
            steps,
            missing,
            hits,
            answer=hits[0]["excerpt"] if hits else None,
            kind="extract",
            citation=1,
        )
    if action.tool in ("sequence", "track") and not pair_scene:
        await renew(db, request, user, generation)
        return response(action, steps, missing, hits)
    can_generate = grounding.available()
    if not can_generate:
        missing.add("verifier")
    if named_motion and (not can_generate or not hits):
        await renew(db, request, user, generation)
        await hydrate(db, user, generation, hits, body, recheck=True)
        return response(action, steps, missing, hits)
    if pair_scene and (not can_generate or "labels" in missing or "visual" in missing):
        await renew(db, request, user, generation)
        return response(action, steps, missing, hits)
    quote = None
    verified: list[tuple[int, str]] = []
    check_individually = bool(pair_scene or named_motion or (visual_search and scene))
    visual_motion = bool(action.tool == "visual" and scene and (kind != "appearance"))
    original = {(h["video_id"], h["frame_ms"]): h for h in hits} if visual_search else {}
    hits = hits[:9]
    motion = bool(pair_scene and kind != "appearance")
    # The initial scoped transaction protects projection reads only. Never hold
    # it while waiting on a local generation process or a queued request.
    inspected: set[tuple] = set()
    # Accurate can return several independently checked moments. Ask AI only
    # needs one answer. Both retain the same overall verification deadline.
    max_clips = 9 if isinstance(body, SearchQuestion) else 3
    entries = []
    motion_prompts: ModuleType = motion_v2
    if pair_scene:
        motion_prompts = pair_v1
        entries = await marked_inputs(
            db, user, hits, sources, inspected, motion, max_clips=max_clips
        )
    elif named_motion and can_generate:
        motion_prompts = action_v1
        entries = await marked_inputs(
            db,
            user,
            hits,
            sources,
            inspected,
            visual_motion,
            max_clips=settings.visual_review_budget,
            subjects=1,
        )
        if hits and not entries:
            missing.add("motion")
    if not compare_frames:
        await db.commit()
    for attempt in range(3 if visual_search else 2):
        if not (pair_scene or named_motion):
            entries = (
                await inputs(hits, sources, inspected, motion=visual_motion) if can_generate else []
            )
        elif pair_scene and hits and not entries and not attempt:
            missing.add("shared_samples")
        if can_generate and len(entries) < len(hits) and not attempt:
            missing.add("limited")
        if can_generate and entries:
            report(body, "agent_verify")
            declined: set[int] = set()
            try:
                if check_individually:
                    limit = body.limit if isinstance(body, SearchQuestion) else 1
                    target = (
                        "both people outlined in magenta " + pair_scene if pair_scene else scene
                    )
                    confirmed_events = set()
                    async with asyncio.timeout_at(review_deadline):
                        for entry in entries:
                            candidate = hits[entry["id"] - 1]
                            event = candidate["video_id"], candidate.get("_event")
                            if event in confirmed_events:
                                missing.add("limited")
                                continue
                            if motion or visual_motion:
                                match = await evaluate_action(
                                    model,
                                    scene,
                                    [entry],
                                    declined,
                                    prompts=motion_prompts,
                                )
                            else:
                                match = await evaluate(
                                    model, target, [entry], target, declined=declined
                                )
                            if match:
                                verified.append(match)
                                if event[1] is not None:
                                    confirmed_events.add(event)
                                if len(verified) >= limit:
                                    break
                elif visual_motion:
                    async with asyncio.timeout_at(review_deadline):
                        quote = await evaluate_action(
                            model, scene, entries, declined, prompts=motion_v2
                        )
                else:
                    async with asyncio.timeout_at(review_deadline if visual_search else None):
                        quote = await evaluate(
                            model, question, entries, scene, declined=declined, issues=missing
                        )
            except ConnectionAbortedError:
                raise HTTPException(499) from None
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, TimeoutError):
                missing.add("verifier")
                can_generate = False
                await model.close()
            for ref in declined:
                rejected = hits[ref - 1]
                rejected["_declined"] = True
                # The retry has its own references and scores. Carry a rejection
                # back only to the exact frame that was inspected.
                if original and (
                    prior := original.get((rejected["video_id"], rejected["frame_ms"]))
                ):
                    prior["_declined"] = True
            if verified:
                quote = verified[0]
            if can_generate or quote or declined:
                checked = len(declined) + len(verified) if check_individually else len(entries)
                if visual_motion and not check_individually:
                    checked = len(declined) + int(bool(quote))
                elif (
                    not check_individually
                    and scene
                    and quote
                    and hits[quote[0] - 1].get("frame_ms") is not None
                ):
                    checked = sum(
                        1 for entry in entries if entry["id"] <= quote[0] and entry.get("image")
                    )
                steps.append(
                    {
                        "tool": "verify",
                        "result": "supported" if quote else "insufficient",
                        "count": checked,
                    }
                )
        if named_motion:
            # Retry the next original peaks with exactly the same reviewed
            # subject and action. Never relax the label or recycle a rejection.
            if (
                attempt
                or quote
                or not can_generate
                or not entries
                or len(entries) < settings.visual_review_budget
                or len(inspected) >= len(hits)
                or asyncio.get_running_loop().time() >= review_deadline
            ):
                break
            async with engine.begin() as fresh:
                await renew(fresh, request, user, generation)
                sources = await hydrate(
                    fresh, user, generation, hits, body, recheck=True, retry=True
                )
                entries = await marked_inputs(
                    fresh,
                    user,
                    hits,
                    sources,
                    inspected,
                    visual_motion,
                    max_clips=settings.visual_review_budget,
                    subjects=1,
                )
            continue
        if (
            attempt == 1
            and visual_search
            and scene
            and not quote
            and can_generate
            and not pair_scene
            and "conflict" not in missing
            and asyncio.get_running_loop().time() < review_deadline
        ):
            # A correction can crowd out a valid result in the original ranking.
            # Review one last bounded batch, never rewriting or reusing rejected ticks.
            remaining = [hit for key, hit in original.items() if key not in inspected]
            if remaining:
                hits = remaining[:9]
                async with engine.begin() as fresh:
                    await renew(fresh, request, user, generation)
                    sources = await hydrate(
                        fresh, user, generation, hits, body, recheck=True, retry=True
                    )
                continue
        if (
            (not hits and action.tool == "visual" and "visual" in missing)
            or "conflict" in missing
            or quote
            or attempt
            or not (action.correctable or pair_scene)
            or (pair_scene and not can_generate)
            or (original and not can_generate)
            or (not can_generate and any(h.get("literal") for h in hits))
        ):
            break
        followup = action
        rewrite = None
        report(body, "agent_correct")
        if can_generate:
            try:
                async with asyncio.timeout_at(review_deadline if visual_search else None):
                    proposal = await revise(
                        model, pair_scene or question, pair_scene or action.query
                    )
                rewrite = proposal.rewrite
                if (
                    action.tool == "hybrid"
                    and proposal.channel != "hybrid"
                    and retry_terms(question, action.query, rewrite) == rewrite
                ):
                    followup = Plan(
                        tool="visual" if proposal.channel == "frame" else "caption", query=rewrite
                    )
            except ConnectionAbortedError:
                raise HTTPException(499) from None
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, TimeoutError):
                missing.add("rewrite")
        if visual_search and asyncio.get_running_loop().time() >= review_deadline:
            missing.add("limited")
            break
        corrected = retry_terms(pair_scene or question, pair_scene or action.query, rewrite)
        if not corrected:
            break
        steps.append({"tool": "correct", "result": "rewrite" if corrected == rewrite else "focus"})
        if followup.tool != action.tool:
            steps.append({"tool": "plan", "result": followup.tool})
        async with engine.begin() as fresh:
            await renew(fresh, request, user, generation)
            await hydrate(fresh, user, generation, hits, body, recheck=True, retry=True)
            more, unavailable = await retrieve(fresh, user, body, followup, corrected, generation)
            missing.update(unavailable)
            hits = shortlist([more, hits], origins=("retry", "original"), weights={"retry": 0.65})
            sources = await hydrate(fresh, user, generation, hits, body)
            if pair_scene:
                entries = await marked_inputs(
                    fresh, user, hits, sources, inspected, motion, max_clips=max_clips
                )
            steps.append({"tool": "retrieve", "count": len(more)})
    if visual_search:
        # A retry has its own references. Resolve every independent verdict
        # before restoring the original, scoped candidates for manual review.
        if quote:
            confirmed = []
            for index, description in verified or [quote]:
                cited = hits[index - 1]
                original.pop((cited["video_id"], cited["frame_ms"]), None)
                confirmed.append(
                    dict(
                        cited,
                        _verified_visual=True,
                        _verified_motion=visual_motion,
                        excerpt=description,
                    )
                )
            hits = [*confirmed, *original.values()]
            quote = 1, quote[1]
        elif original:
            hits = list(original.values())
    async with engine.begin() as fresh:
        await renew(fresh, request, user, generation)
        await hydrate(fresh, user, generation, hits, body, recheck=True)
        if quote:
            ref, answer = quote
            selected = hits[ref - 1]
            if visual_motion:
                selected["_verified_motion"] = True
            if pair_scene:
                hits = [
                    dict(hits[index - 1], _verified_pair=True, excerpt=description)
                    for index, description in verified
                ]
                ref = 1
            if "frame_ms" not in selected:
                # Bind the delivered answer to the original projection even if
                # prompt delimiters in source material had to be escaped.
                text = selected.get("excerpt") or selected.get("label")
                if not text or answer not in text:
                    return response(action, steps, missing, hits)
            return response(
                action,
                steps,
                missing,
                hits,
                answer=answer,
                kind="visual" if "frame_ms" in selected else "extract",
                citation=ref,
            )
        if pair_scene:
            hits = [hit for hit in hits if not hit.get("_declined")]
        return response(action, steps, missing, hits)


async def run_current(body, request, user, db, model):
    try:
        return await run_agent(body, request, user, db, model)
    except NewGeneration:
        # The original connection was committed before inference. Discard the
        # stale evidence and model process before acquiring a new snapshot.
        await model.close()
    if await request.is_disconnected():
        raise HTTPException(499)
    emit("agent.step", logging.DEBUG, tool="retrieve", outcome="restart")
    async with engine.begin() as fresh:
        await check_actor(fresh, request, user)
        return await run_agent(body, request, user, fresh, model)


@library.post("/agent/query", response_model=AgentResult)
async def ask(
    body: Question, request: Request, user=Depends(require("read")), db=Depends(transaction)
):
    shared = (
        body.capture.model
        if isinstance(body, SearchQuestion) and isinstance(body.capture, Nearby)
        else None
    )
    model = shared or grounding.Grounder(request.is_disconnected)
    try:
        async with asyncio.timeout(165):
            result = await run_current(body, request, user, db, model)
            pages.annotate(body.question, {"agent": result})
            for step in result["steps"]:
                emit(
                    "agent.step",
                    logging.DEBUG,
                    tool=step.get("tool"),
                    count=step.get("count"),
                    outcome=step.get("result"),
                )
            emit(
                "agent.complete",
                strategy=result["strategy"],
                results=len(result["items"]),
                missing=len(result["limitations"]),
                gaps=result["limitations"],
                outcome=result["state"],
            )
            return result
    except TimeoutError:
        raise HTTPException(504, "Evidence review timed out") from None
    finally:
        if not shared:
            await model.close()
