from __future__ import annotations

import io
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from PIL import Image
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.worker.adapters import MultimodalEmbedder
from apps.worker.adapters.vllm_client import (
    _parse_json_payload,
    encode_image_data_url,
    resolve_chat_completions_url,
)
from packages.core.config import Settings
from packages.core.db import (
    Appearance,
    Entity,
    EntityEdge,
    Event,
    Scene,
    TranscriptSegment,
    VideoSummary,
    session_scope,
)
from packages.core.storage import ObjectStore
from packages.core.vector import QdrantVectorIndex

logger = logging.getLogger(__name__)

MAX_VISUAL_INSPECT_SPAN_MS = 50_000


class AgentStepPlanner(Protocol):
    async def next_action(self, *, system_prompt: str, user_prompt: str, step: int) -> dict[str, Any]: ...
    async def inspect_frames(self, *, question: str, frames: list[Image.Image]) -> str: ...


@dataclass(frozen=True, slots=True)
class AgentStepTrace:
    step: int
    thought: str
    tool: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


@dataclass(slots=True)
class HAVENResult:
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    steps: list[AgentStepTrace] = field(default_factory=list)
    iterations: int = 0
    model: str = "google/gemma-4-12b"
    visual_confirmed: bool = False


def build_haven_system_prompt(max_steps: int = 8) -> str:
    """HAVEN 4-part prompt structure (Role, Tools, Policy Invariants, Output JSON)."""
    return (
        "### Part 1 - Role & Objective\n"
        "You are HAVEN, a multi-granularity video reasoning agent over a 4-tier hierarchical index "
        "(Global Summary, Scenes, Entities/Social Graph, Events, Transcripts, Keyframes).\n\n"
        "### Part 2 - Tool Catalog\n"
        "1. global_scene_browse(query): Browse Global Summary and Scenes to locate candidate ranges.\n"
        "2. entity_search(query): Search named Entities, Appearances, and Social Graph links.\n"
        "3. clip_text_search(query, video_id?, start_ms?, end_ms?): Search event captions/transcripts/OCR.\n"
        "4. clip_visual_search(query, video_id?, start_ms?, end_ms?): EmbeddingGemma 2 visual+fused search.\n"
        "5. clip_inspect(video_id, start_ms, end_ms): Fetch full event captions, OCR & transcripts in span.\n"
        "6. visual_inspect(question, video_id, start_ms, end_ms): Inspect keyframes in <50s span via VLM.\n"
        "7. finish(answer, citations): Return grounded answer with [{video_id, start_ms, end_ms, label}].\n\n"
        "### Part 3 - Policy Invariants\n"
        "- Invariant A (Visual Fallback): After 3 text search misses, call clip_visual_search.\n"
        "- Invariant B (<50s Span Discipline): Never call visual_inspect on spans > 50000 ms; narrow first with clip_inspect.\n"
        "- Invariant C (Visual Confirmation): Confirm visual/multimodal answers via visual_inspect before finish.\n"
        f"- Invariant D (Step Budget): Stay within max_steps={max_steps}.\n\n"
        "### Part 4 - Output Format\n"
        'Return ONLY JSON: {"thought": "...", "tool": "<tool_name>", "arguments": {...}}.'
    )


class VLLMHAVENPlanner:
    """Swappable Gemma 4 vLLM planner & visual inspector for HAVEN."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8001/v1",
        model: str = "google/gemma-4-12b",
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = resolve_chat_completions_url(base_url)
        self.model = model
        self.api_key = api_key
        self._client = client

    async def _post(self, payload: dict[str, Any]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self._client is not None:
            r = await self._client.post(self.url, json=payload, headers=headers, timeout=30.0)
            r.raise_for_status()
            data = r.json()
        else:
            async with httpx.AsyncClient(timeout=30.0) as http:
                r = await http.post(self.url, json=payload, headers=headers)
                r.raise_for_status()
                data = r.json()
        return str((data.get("choices") or [{}])[0].get("message", {}).get("content", ""))

    async def next_action(self, *, system_prompt: str, user_prompt: str, step: int) -> dict[str, Any]:
        raw = await self._post(
            {
                "model": self.model,
                "temperature": 0.1,
                "max_tokens": 384,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        )
        return _parse_json_payload(raw)

    async def inspect_frames(self, *, question: str, frames: list[Image.Image]) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": f"Visual confirmation question: {question}"}]
        for fr in frames[:6]:
            content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fr)}})
        return await self._post(
            {
                "model": self.model,
                "temperature": 0.1,
                "max_tokens": 256,
                "messages": [
                    {"role": "system", "content": "Answer strictly from what is visible in the keyframes."},
                    {"role": "user", "content": content},
                ],
            }
        )


async def run_haven_agent(
    question: str,
    *,
    embedder: MultimodalEmbedder,
    qdrant: QdrantVectorIndex,
    db_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    settings: Settings,
    video_ids: list[uuid.UUID] | None = None,
    max_steps: int = 8,
    planner: AgentStepPlanner | None = None,
    on_step: Callable[[AgentStepTrace], Awaitable[None]] | None = None,
) -> HAVENResult:
    """Execute bounded HAVEN Think-Act-Observe reasoning loop."""
    active_planner = planner or VLLMHAVENPlanner(
        base_url=settings.vllm_base_url,
        model=settings.vllm_model,
        api_key=settings.vllm_api_key,
    )
    sys_prompt = build_haven_system_prompt(max_steps=max_steps)
    traces: list[AgentStepTrace] = []
    text_misses = 0
    visual_confirmed = False
    history: list[dict[str, Any]] = []

    async def _exec_tool(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal text_misses, visual_confirmed
        q_str = str(args.get("query", question))
        vid_arg = args.get("video_id")
        target_vids = [uuid.UUID(str(vid_arg))] if vid_arg else video_ids

        if tool_name == "global_scene_browse":
            async with session_scope(db_factory) as session:
                sum_stmt = select(VideoSummary)
                sc_stmt = select(Scene).order_by(Scene.start_ms.asc())
                if target_vids:
                    sum_stmt = sum_stmt.where(VideoSummary.video_id.in_(target_vids))
                    sc_stmt = sc_stmt.where(Scene.video_id.in_(target_vids))
                summaries = (await session.scalars(sum_stmt.limit(5))).all()
                scenes = (await session.scalars(sc_stmt.limit(20))).all()
                return {
                    "global_summaries": [{"video_id": str(s.video_id), "summary": s.global_summary} for s in summaries],
                    "scenes": [
                        {
                            "video_id": str(sc.video_id),
                            "title": sc.title,
                            "summary": sc.summary,
                            "start_ms": sc.start_ms,
                            "end_ms": sc.end_ms,
                        }
                        for sc in scenes
                    ],
                }

        if tool_name == "entity_search":
            async with session_scope(db_factory) as session:
                ents = (
                    await session.scalars(
                        select(Entity).where(Entity.name.ilike(f"%{q_str}%")).limit(10)
                    )
                ).all()
                ent_ids = [e.id for e in ents]
                apps = (
                    (
                        await session.scalars(
                            select(Appearance).where(Appearance.entity_id.in_(ent_ids)).limit(25)
                        )
                    ).all()
                    if ent_ids
                    else []
                )
                edges = (
                    (
                        await session.scalars(
                            select(EntityEdge)
                            .where(
                                or_(
                                    EntityEdge.source_entity_id.in_(ent_ids),
                                    EntityEdge.target_entity_id.in_(ent_ids),
                                )
                            )
                            .limit(15)
                        )
                    ).all()
                    if ent_ids
                    else []
                )
                return {
                    "entities": [{"id": str(e.id), "name": e.name, "color": e.color} for e in ents],
                    "appearances": [
                        {"video_id": str(a.video_id), "start_ms": a.start_ms, "end_ms": a.end_ms}
                        for a in apps
                    ],
                    "co_occurrences": [
                        {
                            "source": str(ed.source_entity_id),
                            "target": str(ed.target_entity_id),
                            "count": ed.co_occurrence_count,
                        }
                        for ed in edges
                    ],
                }

        if tool_name == "clip_text_search":
            async with session_scope(db_factory) as session:
                stmt = select(Event).where(
                    or_(
                        Event.caption.ilike(f"%{q_str}%"),
                        Event.transcript_text.ilike(f"%{q_str}%"),
                        Event.ocr_text.ilike(f"%{q_str}%"),
                    )
                )
                if target_vids:
                    stmt = stmt.where(Event.video_id.in_(target_vids))
                if args.get("start_ms") is not None:
                    stmt = stmt.where(Event.end_ms > int(args["start_ms"]))
                if args.get("end_ms") is not None:
                    stmt = stmt.where(Event.start_ms < int(args["end_ms"]))
                rows = (await session.scalars(stmt.limit(10))).all()
                if not rows:
                    text_misses += 1
                return {
                    "hits": [
                        {
                            "video_id": str(r.video_id),
                            "event_id": str(r.id),
                            "start_ms": r.start_ms,
                            "end_ms": r.end_ms,
                            "caption": r.caption,
                            "transcript": r.transcript_text,
                        }
                        for r in rows
                    ],
                    "visual_fallback_required": text_misses >= 3,
                }

        if tool_name == "clip_visual_search":
            vec = (await embedder.embed_texts([q_str]))[0].tolist()
            try:
                hits = await qdrant.query_multiview_rrf(
                    {"visual": vec, "fused": vec},
                    limit=8,
                    video_ids=[str(v) for v in target_vids] if target_vids else None,
                    start_ms_gte=int(args["start_ms"]) if args.get("start_ms") is not None else None,
                    end_ms_lte=int(args["end_ms"]) if args.get("end_ms") is not None else None,
                )
            except Exception:
                hits = []
            return {
                "hits": [
                    {
                        "video_id": h.video_id,
                        "event_id": h.event_id,
                        "start_ms": h.start_ms,
                        "end_ms": h.end_ms,
                        "score": h.score,
                    }
                    for h in hits
                ]
            }

        if tool_name == "clip_inspect":
            s_ms = int(args.get("start_ms", 0))
            e_ms = int(args.get("end_ms", s_ms + 30_000))
            async with session_scope(db_factory) as session:
                ev_stmt = select(Event).where(Event.end_ms > s_ms, Event.start_ms < e_ms)
                tr_stmt = select(TranscriptSegment).where(
                    TranscriptSegment.end_ms > s_ms, TranscriptSegment.start_ms < e_ms
                )
                if target_vids:
                    ev_stmt = ev_stmt.where(Event.video_id.in_(target_vids))
                    tr_stmt = tr_stmt.where(TranscriptSegment.video_id.in_(target_vids))
                evs = (await session.scalars(ev_stmt.order_by(Event.start_ms.asc()).limit(20))).all()
                trs = (await session.scalars(tr_stmt.order_by(TranscriptSegment.start_ms.asc()).limit(20))).all()
                return {
                    "events": [
                        {
                            "video_id": str(ev.video_id),
                            "event_id": str(ev.id),
                            "start_ms": ev.start_ms,
                            "end_ms": ev.end_ms,
                            "caption": ev.caption,
                            "ocr": ev.ocr_text,
                        }
                        for ev in evs
                    ],
                    "transcript": [
                        {
                            "start_ms": t.start_ms,
                            "end_ms": t.end_ms,
                            "speaker_id": t.speaker_id,
                            "text": t.text,
                        }
                        for t in trs
                    ],
                }

        if tool_name == "visual_inspect":
            s_ms = int(args.get("start_ms", 0))
            e_ms = int(args.get("end_ms", s_ms + 20_000))
            if (e_ms - s_ms) > MAX_VISUAL_INSPECT_SPAN_MS:
                return {
                    "error": f"Invariant B violation: span {e_ms - s_ms}ms > {MAX_VISUAL_INSPECT_SPAN_MS}ms. Narrow with clip_inspect first."
                }
            async with session_scope(db_factory) as session:
                ev_stmt = select(Event).where(Event.end_ms > s_ms, Event.start_ms < e_ms)
                if target_vids:
                    ev_stmt = ev_stmt.where(Event.video_id.in_(target_vids))
                evs = (await session.scalars(ev_stmt.limit(6))).all()
            frames: list[Image.Image] = []
            for ev in evs:
                kf_key = f"videos/{ev.video_id}/keyframes/{ev.id}.webp"
                if await object_store.exists(kf_key):
                    raw = await object_store.get_bytes(kf_key)
                    frames.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            if not frames:
                return {"observation": "No keyframes available in this interval."}
            summary = await active_planner.inspect_frames(
                question=str(args.get("question", question)),
                frames=frames,
            )
            visual_confirmed = True
            return {"visual_observation": summary, "frames_inspected": len(frames)}

        return {"error": f"Unknown tool: {tool_name}"}

    for step in range(1, max_steps + 1):
        user_prompt = (
            f"Question: {question}\n"
            f"Step {step}/{max_steps}. Prior observations:\n{json.dumps(history[-4:])}"
        )
        try:
            action = await active_planner.next_action(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                step=step,
            )
        except Exception as exc:
            logger.warning("HAVEN planner error at step %d: %s", step, exc)
            break

        thought = str(action.get("thought", ""))
        tool = str(action.get("tool", "finish"))
        args = dict(action.get("arguments") or {})

        if tool == "finish":
            trace = AgentStepTrace(
                step=step, thought=thought, tool="finish", arguments=args, observation={"done": True}
            )
            traces.append(trace)
            if on_step:
                await on_step(trace)
            return HAVENResult(
                answer=str(args.get("answer", "")),
                citations=list(args.get("citations") or []),
                steps=traces,
                iterations=step,
                model=settings.vllm_model,
                visual_confirmed=visual_confirmed,
            )

        obs = await _exec_tool(tool, args)
        trace = AgentStepTrace(step=step, thought=thought, tool=tool, arguments=args, observation=obs)
        traces.append(trace)
        history.append({"step": step, "tool": tool, "observation": obs})
        if on_step:
            await on_step(trace)

    return HAVENResult(
        answer="Investigation reached step budget without explicit finish; inspect collected observations.",
        citations=[],
        steps=traces,
        iterations=len(traces),
        model=settings.vllm_model,
        visual_confirmed=visual_confirmed,
    )
