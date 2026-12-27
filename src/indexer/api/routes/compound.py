"""Intersect authorized track and caption intervals before scoring visual evidence."""

import asyncio
import logging
from bisect import bisect_left
from collections import defaultdict
from itertools import batched
from uuid import uuid4

import numpy as np
from fastapi import HTTPException
from sqlalchemy import func, select

from indexer.api.deps import within
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.policy.tracks import approved_purposes, permitted
from indexer.providers import grounding
from indexer.providers.local import enabled, image_space, rank, unpack
from indexer.search import compound, explain, rerank, track_labels
from indexer.search.agent import evaluate, evaluate_action
from indexer.search.moments import distinct_frames, visual_breaks
from indexer.search.sources import snapshot
from indexer.search.track_ids import TrackRef
from indexer.search.track_queries import published_tracks, recordings
from indexer.telemetry import emit, tracked


def parse(text):
    try:
        return compound.parse(text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


def intervals(user, revision, kind, value):
    k, f = t.tracks.c, t.fragments.c
    query = (
        published_tracks(user, kind)
        .where(
            k.revision_id.in_(revision)
            if isinstance(revision, tuple)
            else k.revision_id == revision
        )
        .join(t.fragments, f.track_id == k.id)
        .where(within(t.fragments, user), k.state == "estimated")
        .add_columns(k.revision_id, f.id.label("fragment"), f.start_ms, f.end_ms)
    )
    if kind == "voice":
        query = query.join(t.turns, t.turns.c.fragment_id == f.id).where(
            within(t.turns, user), t.turns.c.overlap_group.is_(None)
        )
    try:
        key = compound.selector(value, kind)
    except ValueError:
        raise HTTPException(422, "Use a valid track or group ID for the requested role") from None
    if isinstance(key, TrackRef):
        return query.where(
            track_labels.group_id(user) == str(key.value) if key.group else k.id == key.value
        )
    if isinstance(key, int):
        return query.where(track_labels.original(user) == f"{kind.title()} {key}")
    return query.where(
        func.lower(k.label) == func.lower(key), k.label != track_labels.original(user)
    )


async def aligned(db, user, revisions, generation, plan, language):
    from .agent import cue_query

    voice = intervals(user, revisions, "voice", plan.voice).subquery()
    face = intervals(user, revisions, "face", plan.face).subquery()
    text = (
        cue_query(user, generation, revisions).add_columns(t.observations.c.revision_id).subquery()
    )
    v, f, c = voice.c, face.c, text.c
    a = func.greatest(v.start_ms, f.start_ms, c.start_ms)
    b = func.least(v.end_ms, f.end_ms, c.end_ms)
    query = (
        select(
            v.revision_id,
            v.label.label("voice"),
            f.label.label("face"),
            f.fragment.label("appearance"),
            v.fragment.label("turn"),
            c.id,
            c.version,
            c.excerpt,
            a.label("start_ms"),
            b.label("end_ms"),
        )
        .select_from(voice)
        .join(
            face,
            (v.revision_id == f.revision_id) & (v.start_ms < f.end_ms) & (f.start_ms < v.end_ms),
        )
        .join(
            text,
            (c.revision_id == v.revision_id)
            & (c.start_ms < func.least(v.end_ms, f.end_ms))
            & (c.end_ms > func.greatest(v.start_ms, f.start_ms)),
        )
        .order_by(v.revision_id, a, b, c.id, f.fragment, v.fragment)
    )
    if language:
        query = query.where(c.language == language)
    spans: dict = defaultdict(list)
    async with db.stream(query.execution_options(yield_per=512)) as cursor:
        async for row in cursor:
            if compound.topic_matches(plan.topic, row.excerpt):
                spans[row.revision_id].append(row)
    return spans


@tracked
async def score_frames(db, user, source, spans, features):
    """Read the small timestamp arrays first, then only batches in matching spans."""
    table = t.frame_batches
    col = table.c
    where = (within(table, user), col.revision_id == source.id, col.space == image_space())
    batches = (
        await db.execute(select(col.ordinal, col.times_ms).where(*where).order_by(col.ordinal))
    ).all()
    if not batches:
        return [], 0
    samples = [(ms, ordinal, index) for ordinal, times in batches for index, ms in enumerate(times)]
    selected: dict[int, list[tuple]] = {}
    for s in spans:
        i = bisect_left(samples, (s.start_ms,))
        while i < len(samples) and samples[i][0] < s.end_ms:
            ms, ordinal, index = samples[i]
            selected.setdefault(ordinal, []).append((index, ms, s))
            i += 1
    scored = []
    for block in batched(selected, 128):
        rows = await db.execute(select(table).where(*where, col.ordinal.in_(block)))
        for batch in rows:
            vectors = unpack(batch.embeddings, len(batch.times_ms))
            scores = vectors @ features.T
            for index, ms, s in selected[batch.ordinal]:
                scored.append((ms, s, scores[index].tolist()))
    return scored, len(samples)


def ranked(rows, facets, limit, *, use_reranker=True):
    # Label and time restrictions are gates. Each independent visual clause votes
    # once. An uncorroborated visual suggestion never qualifies as a verified hit.
    pool = []
    curves: dict = defaultdict(list)
    for source, ms, span, values in rows:
        # A failed facet can separate two otherwise nearby positive actions.
        binding = (source.video_id, span.id, span.version, span.appearance, span.turn)
        curves[binding].append((ms, min(values)))
        if not all(score > 0 for score in values):
            continue
        pool.append((source, ms, span, values, binding))
    votes: list[dict[str, dict]] = [{} for _ in pool]
    for i, (name, _) in enumerate(facets):
        order = sorted(range(len(pool)), key=lambda j: (-pool[j][3][i], pool[j][1]))
        rank = 0
        last = None
        for j, pos in enumerate(order, 1):
            value = pool[pos][3][i]
            if value != last:
                rank = j
                last = value
            votes[pos][name] = {"rank": rank, "score": value, "at": pool[pos][1]}
    output = []
    for (source, ms, span, values, binding), signals in zip(pool, votes, strict=True):
        score = sum(1 / (60 + item["rank"]) for item in signals.values())
        matches = {
            "voice": {"at": ms, "text": span.voice, "score": 1.0},
            "face": {"at": ms, "text": span.face, "score": 1.0},
            "keyword": {"at": ms, "score": 1.0},
            "frame": {"at": ms, "score": float(np.mean(values))},
        }
        item = {
            "_binding": binding,
            "id": f"{span.id}/{span.version}/{span.appearance}/{span.turn}/{ms}",
            "video_id": source.video_id,
            "title": source.title,
            "start_ms": max(ms - 2000, span.start_ms),
            "end_ms": min(ms + 4000, span.end_ms),
            "frame_ms": ms,
            "face_fragment_id": span.appearance,
            "excerpt": span.excerpt,
            "matches": matches,
            "rank_score": score,
            "alignment": "overlap",
        }
        explanation = explain.combined(dict(item, matches={**matches, **signals}))
        item["explanation"] = dict(explanation, reason="compound", confidence=1)
        output.append(item)
    output.sort(key=lambda x: (-x["rank_score"], x["frame_ms"], x["id"]))
    if use_reranker:
        rerank.balance(output)
    # Overlapping playback padding says nothing about whether two measured
    # actions are the same. Suppress only inside one binding and one peak.
    by_binding: dict = defaultdict(list)
    for item in output:
        by_binding[item.pop("_binding")].append(item)
    selected: set[str] = set()
    for binding, hits in by_binding.items():
        edges = visual_breaks(curves[binding])
        ranked_hits = ((hit["frame_ms"], hit["rank_score"]) for hit in hits)
        ticks = {tick for tick, _ in distinct_frames(ranked_hits, edges=edges)}
        selected.update(hit["id"] for hit in hits if hit["frame_ms"] in ticks)
    return [item for item in output if item["id"] in selected][: limit + 1]


async def eligible_pages(db, user, candidates):
    for page in batched(await db.execute(candidates), 512):
        approved = await approved_purposes(db, user, [source.id for source in page])
        eligible = (s for s in page if {"voice", "face"} <= approved.get(s.id, set()))
        for group in batched(eligible, 128):
            yield group


async def aligned_sources(db, user, candidates, generation, plan, language):
    async for group in eligible_pages(db, user, candidates):
        revisions = tuple(s.id for s in group)
        spans = await aligned(db, user, revisions, generation, plan, language)
        for source in group:
            if source.id in spans:
                yield source, spans[source.id]


@tracked
async def retrieve(
    db, user, plan, *, video_ids=(), language=None, limit=12, vectors=None, use_reranker=True
):
    generation = await snapshot(db, user)
    missing = set()
    facets = plan.descriptions()
    rows: list[tuple] = []
    frame_count = 0
    # Prune sources without both requested roles before paying for individual
    # permission checks or reading any caption text or vector batches.
    candidates = recordings(user, "face").where(
        intervals(user, t.revisions.c.id, "voice", plan.voice).correlate(t.revisions).exists(),
        intervals(user, t.revisions.c.id, "face", plan.face).correlate(t.revisions).exists(),
    )
    if video_ids:
        candidates = candidates.where(t.sources.c.id.in_(video_ids))
    if not enabled():
        missing.add("visual")
    if not generation:
        missing.add("empty")
    if not missing:
        async for source, spans in aligned_sources(
            db, user, candidates, generation, plan, language
        ):
            if vectors is None:
                try:
                    vectors = await rank(
                        {
                            "channel": "image",
                            "operation": "questions",
                            "queries": [text for _, text in facets],
                            "retain": True,
                        },
                        range(len(facets)),
                    )
                except (RuntimeError, ValueError, OSError, KeyError, TypeError):
                    missing.add("visual")
                    break
            scored, n = await score_frames(db, user, source, spans, vectors)
            if not n:
                missing.add("unindexed")
            rows.extend((source, ms, span, values) for ms, span, values in scored)
            frame_count += len(scored)
    hits = ranked(rows, facets, limit, use_reranker=use_reranker)
    emit(
        "search.joint",
        logging.WARNING if missing else logging.INFO,
        frames=frame_count,
        channels=len(facets),
        missing=len(missing),
        results=min(limit, len(hits)),
        generation_id=generation,
    )
    return {
        "constrained": True,
        "items": hits[:limit],
        "has_more": len(hits) > limit,
        "missing": sorted(missing),
        "joint": {
            "voice": plan.voice,
            "face": plan.face,
            "topic": plan.topic,
            "scene": plan.scene,
            "frames": frame_count,
            "facets": dict(facets),
        },
    }, vectors


async def search(db, user, plan, body):
    result, _ = await retrieve(
        db,
        user,
        plan,
        video_ids=body.filters.video_ids,
        language=body.filters.language,
        limit=body.limit,
        use_reranker=body.rerank,
    )
    return {
        "items": [],
        "citations": [],
        "run_id": uuid4(),
        "state": "partial",
        "answer": None,
        "epoch": str(user["epoch"]),
        "retrieval": result,
        "coverage": {"complete_for_indexed_scope": False},
    }


def observation_times(boxes, ms, motion):
    if ms not in boxes:
        return []
    if not motion:
        return [ms]
    nearby = sorted(t for t in boxes if abs(t - ms) <= 1200)
    if len(nearby) < 3:
        return []
    # Prefer observations on both sides. At a clip boundary use an interior
    # observation as the third picture, always retaining the actual ranked tick.
    a, b = nearby[0], nearby[-1]
    mid = ms if a < ms < b else min(nearby[1:-1], key=lambda t: abs(2 * t - a - b))
    return [a, mid, b]


@tracked
async def marked_frame(db, user, hit, motion=False):
    """Only ask about the marked subject when that face was measured on this frame."""
    from .agent import frame_image
    from .similar import reviewed

    media = await reviewed(db, user, hit["video_id"])
    if not await permitted(db, user, media.revision_id, "face"):
        raise HTTPException(409)
    ms = hit["frame_ms"]
    d = t.detections.c
    fragment = hit["face_fragment_id"]
    detections = await db.execute(
        select(d.box, d.pts).where(
            within(t.detections, user),
            d.fragment_id == fragment,
            d.status == "observed",
            d["class"] == "face",
        )
    )
    boxes = {}
    for box, pts in detections:
        n, den = box["tb"]
        tick = pts * n * 1000 // den
        if hit["start_ms"] <= tick < hit["end_ms"] and abs(tick - ms) <= 1200:
            boxes[tick] = box["xyxy"]
    images = []
    for tick in observation_times(boxes, ms, motion):
        image = await asyncio.to_thread(frame_image, media, tick, boxes[tick])
        if not image:
            return None
        images.append(image)
    if not images:
        return None
    return images if motion else images[0]


async def ask(db, user, request, body, plan, model):
    from .agent import renew, report, row

    report(body, "agent_retrieve")
    generation = await snapshot(db, user)
    ids = (body.video_id,) if body.video_id else ()
    use_reranker = getattr(body, "rerank", True)
    result, vectors = await retrieve(
        db, user, plan, video_ids=ids, limit=9, use_reranker=use_reranker
    )
    items = result["items"]
    steps = [{"tool": "plan", "result": "compound"}, {"tool": "retrieve", "count": len(items)}]
    limitations = set(result["missing"]) | {"labels"}
    if result["has_more"]:
        limitations.add("limited")
    motion = plan.needs_motion()
    entries = []
    if grounding.available():
        for i, hit in enumerate(items[:3], 1):
            try:
                image = await marked_frame(db, user, hit, motion)
            except (OSError, PermissionError, ValueError):
                image = None
            if image and motion:
                entries.append({"id": i, "images": image})
            elif image:
                entries.append({"id": i, "channel": "frame", "image": image})
            elif motion:
                limitations.add("motion")
        if len(entries) < len(items):
            limitations.add("limited")
    elif items:
        limitations.add("verifier")
    accepted = None
    declined: set[int] = set()
    if entries:
        report(body, "agent_verify")
        await db.commit()
        # The verifier sees pixels and visual requirements only. It never sees
        # either alias and cannot use captions to infer a brand or activity.
        scene = "the person whose face is outlined in magenta " + plan.scene
        try:
            if motion:
                accepted = await evaluate_action(model, scene, entries, declined)
            else:
                accepted = await evaluate(model, scene, entries, scene, declined=declined)
        except ConnectionAbortedError:
            raise HTTPException(499) from None
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, TimeoutError):
            limitations.add("verifier")
        steps.append(
            {
                "tool": "verify",
                "result": "supported" if accepted else "insufficient",
                "count": len(declined) + int(bool(accepted)),
            }
        )
        async with engine.begin() as fresh_db:
            await renew(fresh_db, request, user, generation)
            fresh, _ = await retrieve(
                fresh_db,
                user,
                plan,
                video_ids=ids,
                limit=9,
                vectors=vectors,
                use_reranker=use_reranker,
            )
            if fresh != result:
                raise HTTPException(409)
    else:
        await renew(db, request, user, generation)
    hits: list[dict] = []
    for i, hit in enumerate(items, 1):
        info = hit["explanation"]
        if i in declined:
            info = dict(info, reason="declined", confidence=0)
        elif accepted and accepted[0] == i:
            info = dict(
                info, reason="compound_motion" if motion else "compound_visual", confidence=2
            )
        hits.append(
            dict(
                row(
                    hit,
                    "compound",
                    frame_ms=hit["frame_ms"],
                    excerpt=f"Voice · {hit['matches']['voice']['text']}  /  Face · {hit['matches']['face']['text']}  /  {hit['excerpt']}",
                ),
                reference=i,
                explanation=info,
            )
        )
    hits.sort(key=lambda h: -h["explanation"]["confidence"])
    for i, hit in enumerate(hits, 1):
        hit["reference"] = i
    return {
        "strategy": "compound",
        "steps": steps,
        "limitations": sorted(limitations),
        "items": hits,
        "state": "matches" if hits else "insufficient",
        "answer": None,
    }
