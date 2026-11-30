from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from sqlalchemy import select

from apps.api.agent.tools import (
    DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS,
    HAVENToolContext,
    HAVENToolset,
    _parse_ranges,
)
from apps.worker.adapters.vllm import (
    DEFAULT_VLLM_ENDPOINT,
    DEFAULT_VLLM_MODEL,
    _resolve_chat_completions_url,
    _strip_markdown_fences,
)
from packages.core.db.models import Scene, Video
from packages.core.db.session import session_scope

logger = logging.getLogger(__name__)

DEFAULT_MAX_AGENT_STEPS = 10
DEFAULT_CAPTION_MISS_THRESHOLD = 3


class AgentLoopLLM(Protocol):
    async def next_action(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        step: int,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class AgentStepTrace:
    """Single Think-Act-Observe step emitted by the HAVEN agent."""

    step: int
    thought: str
    tool: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


@dataclass(slots=True)
class AgentResult:
    """Final grounded response returned by the Think-Act-Observe loop."""

    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    steps: list[AgentStepTrace] = field(default_factory=list)
    iterations: int = 0
    model: str = DEFAULT_VLLM_MODEL
    visual_confirmed: bool = False


def build_haven_system_prompt(max_steps: int = DEFAULT_MAX_AGENT_STEPS) -> str:
    """HAVEN Appendix G Table 5 4-part prompt structure (Role, Tools, Policy, Output Schema)."""
    return (
        "### Part 1 — Role & Objective\n"
        "You are HAVEN, a multi-granularity video reasoning agent operating over a hierarchical index "
        "(Global Summary G_tilde, Scenes S_tilde, Entities E_g/E_e, Clips, Transcripts, and Proxy Frames). "
        "Synthesize accurate, timestamp-cited answers within a tight iteration budget.\n\n"
        "### Part 2 — Tool Catalog\n"
        "1. global_scene_browse_tool(query): Browse scenes S_tilde + G_tilde summary to find storyline ranges.\n"
        "2. entity_search_tool(query, k1=20, k2=16, recaption=true): Two-stage entity search across E_g -> E_e.\n"
        "3. clip_caption_search_wtime_tool(query, ranges?): BGE-M3 cosine search over event captions filtered by [start_ms, end_ms].\n"
        "4. clip_visual_search_wtime_tool(query, ranges?): SigLIP cross-modal visual search filtered by [start_ms, end_ms].\n"
        "5. clip_caption_inspect_tool(ranges): Fetch full event captions, OCR & transcripts inside intervals.\n"
        "6. visual_inspect_tool(question, ranges): Decode up to 50 frames inside <50s intervals and confirm with VLM.\n"
        "7. finish(answer, citations): Terminate with concise grounded answer and millisecond citations [{video_id, start_ms, end_ms, label}].\n\n"
        "### Part 3 — Mandatory Policy Invariants\n"
        "- Invariant A (Visual Fallback): After 3 caption search misses (clip_caption_search_wtime_tool returning 0 hits), "
        "you MUST invoke clip_visual_search_wtime_tool before retrying caption queries.\n"
        "- Invariant B (>50s Span Discipline): Whenever inspecting spans longer than 50 seconds (50000 ms), you MUST run "
        "clip_caption_inspect_tool first to narrow down candidate sub-intervals <50s prior to calling visual_inspect_tool.\n"
        "- Invariant C (Visual Confirmation): Before calling finish on visual/multimodal questions, run visual_inspect_tool "
        "on the key evidence window (<50s) to confirm what actually appears on screen.\n"
        f"- Invariant D (Step Budget): Never exceed max_steps = {max_steps}. Prefer 3-5 focused steps.\n\n"
        "### Part 4 — Response Format (JSON only)\n"
        'Return ONLY valid JSON: {"thought": "...", "tool": "<tool_name>", "arguments": { ... }}.'
    )


class VLLMAgentLoopLLM:
    """OpenAI-compatible JSON step planner for HAVEN Think-Act-Observe."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_VLLM_ENDPOINT,
        model_name: str = DEFAULT_VLLM_MODEL,
        timeout_s: float = 25.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.completions_url = _resolve_chat_completions_url(endpoint)
        self.model_name = model_name
        self.timeout_s = timeout_s
        self._client = client

    async def next_action(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        step: int,
    ) -> dict[str, Any]:
        del step
        schema = {
            "type": "object",
            "properties": {
                "thought": {"type": "string"},
                "tool": {
                    "type": "string",
                    "enum": [
                        "global_scene_browse_tool",
                        "entity_search_tool",
                        "clip_caption_search_wtime_tool",
                        "clip_visual_search_wtime_tool",
                        "clip_caption_inspect_tool",
                        "visual_inspect_tool",
                        "finish",
                    ],
                },
                "arguments": {"type": "object"},
            },
            "required": ["thought", "tool", "arguments"],
            "additionalProperties": False,
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "haven_step", "strict": True, "schema": schema},
            },
        }
        if self._client is not None:
            resp = await self._client.post(self.completions_url, json=payload, timeout=self.timeout_s)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.completions_url, json=payload)
        resp.raise_for_status()
        content = str(resp.json()["choices"][0]["message"]["content"])
        return json.loads(_strip_markdown_fences(content))


def _spans_covered_by_caption_inspect(
    requested: Sequence[tuple[int, int]],
    inspected: Sequence[tuple[int, int]],
) -> bool:
    if not inspected:
        return False
    for rs, re in requested:
        if any(is_s <= rs and ie >= re for is_s, ie in inspected) or any(
            min(re, ie) > max(rs, is_s) for is_s, ie in inspected
        ):
            continue
        return False
    return True


class _HeuristicFallbackPlanner:
    """Deterministic local fallback planner when no VLM endpoint is reachable."""

    async def next_action(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        step: int,
    ) -> dict[str, Any]:
        del system_prompt
        if step == 1:
            return {
                "thought": "Browse global scenes first to identify candidate intervals.",
                "tool": "global_scene_browse_tool",
                "arguments": {"query": _extract_query_from_prompt(user_prompt)},
            }
        if step == 2:
            return {
                "thought": "Search entities and event captions matching query.",
                "tool": "entity_search_tool",
                "arguments": {"query": _extract_query_from_prompt(user_prompt), "recaption": False},
            }
        if step == 3:
            return {
                "thought": "Inspect caption details over top candidate span.",
                "tool": "clip_caption_search_wtime_tool",
                "arguments": {"query": _extract_query_from_prompt(user_prompt)},
            }
        return {
            "thought": "Verify top visual interval <50s or synthesize final answer.",
            "tool": "finish",
            "arguments": {
                "answer": "Synthesized answer from indexed video storylines and event captions.",
                "citations": [],
            },
        }


def _extract_query_from_prompt(user_prompt: str) -> str:
    for line in user_prompt.splitlines():
        if line.startswith("Question: "):
            return line[len("Question: ") :].strip()
    return user_prompt[:120]


class HAVENLoopAgent:
    """Think-Act-Observe agent with M_0={global_summary} and max_steps=10 guardrails."""

    def __init__(
        self,
        ctx: HAVENToolContext,
        *,
        llm: AgentLoopLLM | None = None,
        max_steps: int = DEFAULT_MAX_AGENT_STEPS,
        require_visual_confirm_before_finish: bool = True,
    ) -> None:
        self.ctx = ctx
        self.tools = HAVENToolset(ctx)
        self.max_steps = max(1, min(20, max_steps))
        self.require_visual_confirm_before_finish = require_visual_confirm_before_finish
        if llm is not None:
            self.llm: AgentLoopLLM = llm
            self.model_name = getattr(llm, "model_name", DEFAULT_VLLM_MODEL)
        else:
            self.llm = VLLMAgentLoopLLM(
                endpoint=str(
                    (ctx.settings.profile_data or {}).get("vllm_endpoint") or DEFAULT_VLLM_ENDPOINT
                ),
                model_name=str(
                    ((ctx.settings.profile_data or {}).get("models") or {}).get("vlm")
                    or DEFAULT_VLLM_MODEL
                ),
            )
            self.model_name = getattr(self.llm, "model_name", DEFAULT_VLLM_MODEL)

    async def _load_initial_memory(self) -> dict[str, Any]:
        """Initialize M_0 = {videos.global_summary, scene_count}."""
        async with session_scope(self.ctx.session_factory) as session:
            stmt = select(Video).where(Video.library_id == self.ctx.library_id)
            if self.ctx.video_id is not None:
                stmt = stmt.where(Video.id == self.ctx.video_id)
            videos = list((await session.scalars(stmt.order_by(Video.created_at.desc()))).all())
            vid_ids = [v.id for v in videos]
            scenes = (
                list(
                    (
                        await session.scalars(
                            select(Scene).where(Scene.video_id.in_(vid_ids)).order_by(Scene.scene_idx.asc())
                        )
                    ).all()
                )
                if vid_ids
                else []
            )
        return {
            "global_summaries": [
                {
                    "video_id": str(v.id),
                    "title": v.title,
                    "duration_ms": int(v.duration_ms),
                    "global_summary": v.global_summary or "",
                }
                for v in videos
            ],
            "scenes_count": len(scenes),
        }

    async def _dispatch_tool(
        self, tool_name: str, args: dict[str, Any], query: str
    ) -> dict[str, Any]:
        if tool_name == "global_scene_browse_tool":
            return await self.tools.global_scene_browse_tool(
                str(args.get("query") or query),
                video_id=args.get("video_id"),
            )
        if tool_name == "entity_search_tool":
            return await self.tools.entity_search_tool(
                str(args.get("query") or query),
                k1=int(args.get("k1") or 20),
                k2=int(args.get("k2") or 16),
                recaption=bool(args.get("recaption", True)),
                video_id=args.get("video_id"),
            )
        if tool_name == "clip_caption_search_wtime_tool":
            return await self.tools.clip_caption_search_wtime_tool(
                str(args.get("query") or query),
                args.get("ranges"),
                limit=int(args.get("limit") or 10),
                video_id=args.get("video_id"),
            )
        if tool_name == "clip_visual_search_wtime_tool":
            return await self.tools.clip_visual_search_wtime_tool(
                str(args.get("query") or query),
                args.get("ranges"),
                limit=int(args.get("limit") or 10),
                video_id=args.get("video_id"),
            )
        if tool_name == "clip_caption_inspect_tool":
            return await self.tools.clip_caption_inspect_tool(
                args.get("ranges") or [],
                video_id=args.get("video_id"),
            )
        if tool_name == "visual_inspect_tool":
            return await self.tools.visual_inspect_tool(
                str(args.get("question") or query),
                args.get("ranges") or [],
                video_id=args.get("video_id"),
            )
        if tool_name == "finish":
            return self.tools.finish(
                str(args.get("answer") or ""),
                args.get("citations") or [],
            )
        return {"error": f"Unknown tool '{tool_name}'"}

    async def run(self, query: str) -> AgentResult:
        m0 = await self._load_initial_memory()
        system_prompt = build_haven_system_prompt(self.max_steps)
        traces: list[AgentStepTrace] = []
        visual_fallback_executed = False
        candidate_ranges: list[list[int]] = []

        for step in range(1, self.max_steps + 1):
            history_text = "\n".join(
                f"Step {tr.step}: {tr.tool}({json.dumps(tr.arguments)}) -> {json.dumps(tr.observation)[:800]}"
                for tr in traces
            )
            user_prompt = (
                f"Question: {query}\n"
                f"Step: {step}/{self.max_steps}\n"
                f"Initial Memory M_0:\n{json.dumps(m0)[:2000]}\n\n"
                f"Guardrail Status: caption_misses={self.ctx.caption_misses}, "
                f"visual_confirmed={self.ctx.visual_confirmed}\n\n"
                f"Trace:\n{history_text or '(none yet)'}"
            )

            try:
                action = await self.llm.next_action(
                    system_prompt=system_prompt, user_prompt=user_prompt, step=step
                )
            except (httpx.HTTPError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
                logger.debug("LLM step %d failed (%s); falling back locally.", step, exc)
                action = await _HeuristicFallbackPlanner().next_action(
                    system_prompt=system_prompt, user_prompt=user_prompt, step=step
                )

            thought = str(action.get("thought") or "").strip()
            tool_name = str(action.get("tool") or "").strip()
            args = dict(action.get("arguments") or {})

            # Enforce Guardrail 1: Visual fallback required after 3 caption search misses
            if (
                self.ctx.caption_misses >= DEFAULT_CAPTION_MISS_THRESHOLD
                and not visual_fallback_executed
                and tool_name == "clip_caption_search_wtime_tool"
            ):
                obs: dict[str, Any] = {
                    "guardrail": "visual_fallback_after_3_caption_misses",
                    "error": (
                        "3 consecutive clip_caption_search_wtime_tool misses reached. "
                        "Switched to clip_visual_search_wtime_tool for cross-modal visual lookup."
                    ),
                }
                tool_name = "clip_visual_search_wtime_tool"
                obs.update(await self._dispatch_tool(tool_name, args, query))
                visual_fallback_executed = True
                traces.append(AgentStepTrace(step, thought, tool_name, args, obs))
                continue

            # Enforce Guardrail 2: On >50s ranges, caption inspect MUST precede visual_inspect_tool
            if tool_name == "visual_inspect_tool":
                req_ranges = _parse_ranges(args.get("ranges"))
                if any(
                    (e - s) > DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS for s, e in req_ranges
                ) and not _spans_covered_by_caption_inspect(
                    req_ranges, self.ctx.inspected_caption_ranges
                ):
                    obs = {
                        "guardrail": "caption_inspect_before_visual_over_50s",
                        "error": (
                            "Range exceeds 50 s (50000 ms) and clip_caption_inspect_tool has not been run on it. "
                            "Running clip_caption_inspect_tool first so you can narrow to <50s sub-windows."
                        ),
                    }
                    inspect_obs = await self.tools.clip_caption_inspect_tool(
                        args.get("ranges") or []
                    )
                    obs["caption_inspect"] = inspect_obs
                    traces.append(
                        AgentStepTrace(step, thought, "clip_caption_inspect_tool", args, obs)
                    )
                    continue

            # Enforce Guardrail 3: Visual confirm before finish (when steps remain & spans exist)
            if (
                tool_name == "finish"
                and self.require_visual_confirm_before_finish
                and not self.ctx.visual_confirmed
                and step < self.max_steps
            ):
                confirm_ranges = candidate_ranges[:2]
                if not confirm_ranges:
                    # Derive <50s range from global_summaries/finish citations if any
                    for cit in args.get("citations") or []:
                        if isinstance(cit, dict) and "start_ms" in cit:
                            s_ms = int(cit["start_ms"])
                            e_ms = min(s_ms + 40_000, max(s_ms + 1000, int(cit.get("end_ms", s_ms + 5000))))
                            confirm_ranges.append([s_ms, e_ms])
                            break
                if confirm_ranges:
                    # Clip safely under 50s for confirmation
                    clipped = [
                        [r[0], min(r[1], r[0] + DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS - 1)]
                        for r in confirm_ranges
                    ]
                    obs = await self.tools.visual_inspect_tool(query, clipped)
                    traces.append(
                        AgentStepTrace(
                            step,
                            thought or "Guardrail: confirming visual frames prior to finish.",
                            "visual_inspect_tool",
                            {"question": query, "ranges": clipped},
                            obs,
                        )
                    )
                    continue

            obs = await self._dispatch_tool(tool_name, args, query)
            if tool_name == "clip_visual_search_wtime_tool":
                visual_fallback_executed = True

            # Harvest candidate time windows from retrieval outputs for citation/visual confirmation
            for key in ("hits", "events", "storylines"):
                for item in obs.get(key) or []:
                    if isinstance(item, dict) and "start_ms" in item and "end_ms" in item:
                        s_ms, e_ms = int(item["start_ms"]), int(item["end_ms"])
                        if e_ms > s_ms:
                            candidate_ranges.append([s_ms, e_ms])

            traces.append(AgentStepTrace(step, thought, tool_name, args, obs))

            if tool_name == "finish":
                return AgentResult(
                    answer=str(obs.get("answer") or ""),
                    citations=list(obs.get("citations") or []),
                    steps=traces,
                    iterations=step,
                    model=self.model_name,
                    visual_confirmed=self.ctx.visual_confirmed,
                )

        # Max-steps reached: return best-effort synthesized answer from gathered observations
        fallback_cits = []
        for s_ms, e_ms in candidate_ranges[:3]:
            fallback_cits.append(
                {
                    "video_id": str(self.ctx.video_id or ""),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "timecode": f"{s_ms}-{e_ms}ms",
                    "url": f"/?v={self.ctx.video_id}&t={s_ms}-{e_ms}" if self.ctx.video_id else f"/?t={s_ms}-{e_ms}",
                }
            )
        return AgentResult(
            answer=(
                traces[-1].observation.get("observation")
                or traces[-1].observation.get("analysis")
                or "Completed maximum reasoning budget with gathered timeline evidence."
            )
            if traces
            else "No video evidence found.",
            citations=fallback_cits,
            steps=traces,
            iterations=len(traces),
            model=self.model_name,
            visual_confirmed=self.ctx.visual_confirmed,
        )


__all__ = [
    "DEFAULT_CAPTION_MISS_THRESHOLD",
    "DEFAULT_MAX_AGENT_STEPS",
    "AgentLoopLLM",
    "AgentResult",
    "AgentStepTrace",
    "HAVENLoopAgent",
    "VLLMAgentLoopLLM",
    "build_haven_system_prompt",
]
