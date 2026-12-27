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
from indexer.search.cues import projected_text
from indexer.search.intent import VISUAL, media_intent
from indexer.telemetry import emit

from .agent import frame_image, renew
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


async def refine(query, result, request, user, db, preview, *, decision=None):
    retrieval = result["retrieval"]
    rows = retrieval["items"]
    selected = multimodal.contenders(rows)
    if not selected or not clips.reranker_available() or AGENT_LOCK.locked():
        return
    plan = media_intent(query, decision)
    # Pure speech and sound searches do not benefit from visual tie-breaking.
    if plan.focus and not plan.focus & (VISUAL | {"ocr"}):
        return

    async with AGENT_LOCK:
        generation = result["snapshot"]
        purpose = "face" if (retrieval.get("person") or {}).get("pair") else None
        media = {}
        for hit in selected:
            video = hit["video_id"]
            if video not in media:
                media[video] = await reviewed(db, user, video)
                if not await permitted(db, user, media[video].revision_id, purpose):
                    return
        preview()
        # Decode only the exact frame already retrieved. A nearby frame can
        # show a different action or belong to a different person's turn.
        try:
            images = []
            for hit in selected:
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
            scores = await clips.moments.compare(
                query, plan.visual, images, [multimodal.context(hit) for hit in selected]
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
                multimodal.rescore(rows, selected, plan, *scores)
                retrieval["comparison"] = "qwen"
