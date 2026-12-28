"""Optional comparison of the leading Fast results using their actual sampled frames."""

import asyncio
import logging
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.deps import request_engine, within
from indexer.db import tables as t
from indexer.policy.tracks import permitted
from indexer.providers import clips
from indexer.providers.grounding import AGENT_LOCK
from indexer.search import multimodal
from indexer.search.agent import packet
from indexer.search.cues import projected_text
from indexer.search.intent import VISUAL, media_intent
from indexer.telemetry import emit

from .agent import frame_image, motion_images, renew
from .similar import reviewed


async def check_edits(db, user, result):
    """A reviewed edit can change text or a label without a new generation."""
    cues = {r["id"]: r["excerpt"] for r in result["items"]}
    labels = {}
    for hit in result["retrieval"]["items"]:
        if hit.get("cue_id"):
            cues[UUID(hit["cue_id"])] = hit["excerpt"]
        for signal in hit["matches"].values():
            if "fragment_id" in signal:
                labels[signal["fragment_id"]] = signal["text"]
            for face in signal.get("faces", ()):
                labels[face["fragment_id"]] = face["text"]
    for section in ("named_clips", "overlap_clips"):
        for track in result.get(section, {}).get("items", []):
            labels[track["fragment_id"]] = track["label"]
    if cues:
        statement = select(t.observations.c.id, projected_text()).where(
            within(t.observations, user), t.observations.c.id.in_(cues)
        )
        if dict((await db.execute(statement)).all()) != cues:
            raise HTTPException(409)
    if labels:
        statement = (
            select(t.fragments.c.id, t.tracks.c.label)
            .join(t.tracks, t.fragments.c.track_id == t.tracks.c.id)
            .where(
                within(t.fragments, user),
                within(t.tracks, user),
                t.fragments.c.id.in_(labels),
                t.tracks.c.state != "uncertain",
            )
        )
        if dict((await db.execute(statement)).all()) != labels:
            raise HTTPException(409)


async def refine(
    query, result, request, user, db, preview, *, decision=None, planner=None, depth=None
):
    retrieval = result["retrieval"]
    rows = retrieval["items"]
    plan = media_intent(query, decision)
    # Pure speech and sound searches do not benefit from visual tie-breaking.
    if plan.focus and not plan.focus & (VISUAL | {"ocr"}):
        return
    visual = plan.focus == VISUAL
    selected = multimodal.contenders(
        rows[:depth] if depth else rows, visual=visual, contextual=bool(plan.focus - VISUAL)
    )
    if not selected or not clips.reranker_available():
        return
    # The planner can own the same GPU lock. Close only this request's child.
    # Grounder.predict can start a fresh verifier for subsequent evidence checks.
    if planner is not None and AGENT_LOCK.locked():
        await planner.close()
    if AGENT_LOCK.locked():
        retrieval["comparison"] = "unavailable"
        return

    async with AGENT_LOCK:
        generation = result["snapshot"]
        purpose = "face" if retrieval.get("person") else None
        media = {}
        for hit in selected:
            video = hit["video_id"]
            if video not in media:
                media[video] = await reviewed(db, user, video)
                if not await permitted(db, user, media[video].revision_id, purpose):
                    return
        preview()
        # Use the same input modality for every contender. Short or sparse
        # windows fall back to comparing the exact indexed ticks for all.
        sequences: list[list[str]] = []
        try:
            if visual and decision and decision.kind == "motion":
                for hit in selected:
                    span = (hit["start_ms"], hit["end_ms"]) if purpose else None
                    clip = await asyncio.to_thread(
                        motion_images,
                        media[hit["video_id"]],
                        hit["matches"]["frame"]["at"],
                        span,
                        video=True,
                    )
                    if not clip:
                        sequences.clear()
                        break
                    sequences.append(clip)
            images = []
            for hit in [] if sequences else selected:
                image = await asyncio.to_thread(
                    frame_image, media[hit["video_id"]], hit["matches"]["frame"]["at"]
                )
                if not image:
                    raise ValueError("Missing sampled frame")
                images.append(image)
        except (RuntimeError, OSError, ValueError):
            retrieval["comparison"] = "unavailable"
            return

        # Release the publication lock during GPU startup and inference.
        await db.commit()
        scores = None
        try:
            comparison_query = plan.visual if visual else query
            if retrieval.get("person") and plan.focus - VISUAL and plan.speech:
                # The role was already enforced by the interval join. Send
                # only the two anonymous predicates to the contextual model.
                comparison_query = packet(visual=plan.visual, speech=plan.speech)
            scores = await clips.moments.compare(
                comparison_query,
                plan.visual,
                images,
                [] if visual else [multimodal.context(hit) for hit in selected],
                **({"sequences": sequences} if sequences else {}),
            )
        except (TimeoutError, RuntimeError, KeyError, TypeError, ValueError, OSError) as exc:
            emit(
                "provider.fallback",
                logging.WARNING,
                provider="reranker",
                reason="unavailable",
                error=exc,
            )

        # Never return a stale result, even on a provider failure.
        async with request_engine(request).begin() as fresh:
            await renew(fresh, request, user, generation)
            for video, previous in media.items():
                current = await reviewed(fresh, user, video)
                if current.revision_id != previous.revision_id or not await permitted(
                    fresh, user, current.revision_id, purpose
                ):
                    raise HTTPException(409)
            await check_edits(fresh, user, result)
            if scores is None:
                retrieval["comparison"] = "unavailable"
            else:
                if visual:
                    multimodal.order_visual(rows, selected, scores[0])
                    retrieval["comparison_input"] = "video" if sequences else "frame"
                else:
                    multimodal.rescore(rows, selected, plan, *scores)
                retrieval["comparison"] = "qwen"
