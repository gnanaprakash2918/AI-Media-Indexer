from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

import httpx
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.vllm import (
    DEFAULT_VLLM_ENDPOINT,
    DEFAULT_VLLM_MODEL,
    _resolve_chat_completions_url,
    _strip_markdown_fences,
)
from packages.core.config import ModelManifest, Settings, manifest_from_settings
from packages.core.db.models import (
    Chapter,
    Event,
    EventLink,
    ModelRun,
    Scene,
    Video,
    ms_range,
)
from packages.core.db.repos.timeline_repo import bulk_upsert

logger = logging.getLogger(__name__)

HAVEN_SCENE_WINDOW_SIZE = 24
HAVEN_SCENE_WINDOW_OVERLAP = 3


@dataclass(frozen=True, slots=True)
class WindowSceneSpec:
    """Contiguous scene range predicted inside one 24-event window."""

    start_pos: int
    end_pos: int  # inclusive index into events list
    title: str
    summary: str


@dataclass(frozen=True, slots=True)
class Stage6HierarchyResult:
    """Summary counts from Stage 6 HAVEN scene hierarchy, chapters, links & global summary."""

    video_id: UUID
    scenes: int
    chapters: int
    links: int
    global_summary: str


class HierarchyLLM(Protocol):
    async def group_scene_window(
        self, window_events: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]: ...

    async def summarize_story_and_links(
        self,
        scenes: Sequence[dict[str, Any]],
        events: Sequence[dict[str, Any]],
    ) -> dict[str, Any]: ...


class VLLMHierarchyLLM:
    """Text-only OpenAI-compatible vLLM adapter for HAVEN Appendix C scene/chapter/link passes."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_VLLM_ENDPOINT,
        model_name: str = DEFAULT_VLLM_MODEL,
        timeout_s: float = 25.0,
        client: Any = None,
    ) -> None:
        self.completions_url = _resolve_chat_completions_url(endpoint)
        self.model_name = model_name
        self.timeout_s = timeout_s
        self._client = client

    async def _post_json(self, payload: dict[str, Any]) -> str:
        import httpx

        if self._client is not None:
            resp = await self._client.post(self.completions_url, json=payload, timeout=self.timeout_s)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.completions_url, json=payload)
        resp.raise_for_status()
        body = resp.json()
        return str(body["choices"][0]["message"]["content"])

    async def group_scene_window(
        self, window_events: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        lines = [
            f"[{ev['pos']}] {ev['start_ms']}..{ev['end_ms']}ms: {ev['summary']}"
            for ev in window_events
        ]
        schema = {
            "type": "object",
            "properties": {
                "scenes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "start_pos": {"type": "integer"},
                            "end_pos": {"type": "integer"},
                            "title": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                        "required": ["start_pos", "end_pos", "title", "summary"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["scenes"],
            "additionalProperties": False,
        }
        raw = await self._post_json(
            {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Group these chronological events into contiguous narrative scenes "
                            "(start_pos..end_pos inclusive) returning strict JSON."
                        ),
                    },
                    {"role": "user", "content": "\n".join(lines)},
                ],
                "temperature": 0.1,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "scene_window", "strict": True, "schema": schema},
                },
            }
        )
        parsed = json.loads(_strip_markdown_fences(raw))
        return list(parsed.get("scenes") or [])

    async def summarize_story_and_links(
        self,
        scenes: Sequence[dict[str, Any]],
        events: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Sequential story-so-far chapter grouping, cross-reference links, and global summary."""
        story_so_far = ""
        chapters_out: list[dict[str, Any]] = []
        links_out: list[dict[str, Any]] = []

        # Process scenes in compact sequential passes carrying story_so_far
        batch_size = 8
        for start in range(0, len(scenes), batch_size):
            batch = scenes[start : start + batch_size]
            scene_lines = [
                f"Scene {sc['scene_idx']} ({sc['start_ms']}..{sc['end_ms']}ms, "
                f"events {sc['start_pos']}..{sc['end_pos']}): {sc['title']} — {sc['summary']}"
                for sc in batch
            ]
            ev_lines = [
                f"EventPos {ev['pos']} ({ev['start_ms']}..{ev['end_ms']}ms): {ev['summary'][:200]}"
                for ev in events
                if batch[0]["start_pos"] <= ev["pos"] <= batch[-1]["end_pos"]
            ]
            schema = {
                "type": "object",
                "properties": {
                    "story_so_far": {"type": "string"},
                    "chapters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_scene_idx": {"type": "integer"},
                                "end_scene_idx": {"type": "integer"},
                                "title": {"type": "string"},
                                "summary": {"type": "string"},
                            },
                            "required": ["start_scene_idx", "end_scene_idx", "title", "summary"],
                            "additionalProperties": False,
                        },
                    },
                    "links": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "src_pos": {"type": "integer"},
                                "dst_pos": {"type": "integer"},
                                "link_type": {
                                    "type": "string",
                                    "enum": [
                                        "setup_payoff",
                                        "recurring_object",
                                        "audio_motif",
                                        "causal",
                                        "callback",
                                    ],
                                },
                                "evidence": {"type": "string"},
                            },
                            "required": ["src_pos", "dst_pos", "link_type", "evidence"],
                            "additionalProperties": False,
                        },
                    },
                    "global_summary": {"type": "string"},
                },
                "required": ["story_so_far", "chapters", "links", "global_summary"],
                "additionalProperties": False,
            }
            prompt = (
                f"Story so far:\n{story_so_far or '(start of video)'}\n\n"
                f"Current scenes:\n" + "\n".join(scene_lines) + "\n\n"
                + "Events in span:\n" + "\n".join(ev_lines[:40])
            )
            raw = await self._post_json(
                {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Update story_so_far, group contiguous scenes into chapters, "
                                "extract cross-reference links (setup_payoff, recurring_object, "
                                "audio_motif, causal, callback), and synthesize global_summary."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "story_chapters", "strict": True, "schema": schema},
                    },
                }
            )
            parsed = json.loads(_strip_markdown_fences(raw))
            story_so_far = str(parsed.get("story_so_far") or story_so_far).strip()
            chapters_out.extend(parsed.get("chapters") or [])
            links_out.extend(parsed.get("links") or [])
            global_summary = str(parsed.get("global_summary") or story_so_far).strip()

        return {
            "chapters": chapters_out,
            "links": links_out,
            "global_summary": global_summary if scenes else "",
        }


def build_event_windows(
    n_events: int,
    *,
    window_size: int = HAVEN_SCENE_WINDOW_SIZE,
    overlap: int = HAVEN_SCENE_WINDOW_OVERLAP,
) -> list[tuple[int, int]]:
    """Return inclusive-exclusive [start, end) windows sliding with window=24, overlap=3."""
    if n_events <= 0:
        return []
    win = max(2, window_size)
    ov = max(0, min(overlap, win - 1))
    step = max(1, win - ov)
    windows: list[tuple[int, int]] = []
    pos = 0
    while pos < n_events:
        end = min(n_events, pos + win)
        windows.append((pos, end))
        if end >= n_events:
            break
        pos += step
    return windows


def reconcile_window_scenes(
    n_events: int,
    window_predictions: Sequence[tuple[int, int, Sequence[dict[str, Any]]]],
) -> list[WindowSceneSpec]:
    """Reconcile overlapping 24-event (overlap=3) scene groupings into contiguous global scenes."""
    if n_events <= 0:
        return []

    # Collect interior split boundaries (where a new scene starts inside a window)
    boundary_votes: dict[int, int] = {}
    scene_descriptions: dict[tuple[int, int], tuple[str, str]] = {}

    for w_start, w_end, raw_scenes in window_predictions:
        if not raw_scenes:
            continue
        sorted_sc = sorted(
            raw_scenes,
            key=lambda s: (int(s.get("start_pos", w_start)), int(s.get("end_pos", w_end - 1))),
        )
        for idx, sc in enumerate(sorted_sc):
            sp = max(w_start, min(w_end - 1, int(sc.get("start_pos", w_start))))
            ep = max(sp, min(w_end - 1, int(sc.get("end_pos", w_end - 1))))
            title = str(sc.get("title") or "").strip()
            summary = str(sc.get("summary") or "").strip()
            scene_descriptions[(sp, ep)] = (title, summary)
            if idx > 0 and 0 < sp < n_events:
                # Interior splits away from window edges carry stronger weight than edge artifacts
                edge_dist = min(sp - w_start, (w_end - 1) - sp)
                weight = 2 if edge_dist >= 2 else 1
                boundary_votes[sp] = boundary_votes.get(sp, 0) + weight

    # Deduplicate nearby boundaries within overlap=3 window tolerance
    splits: list[int] = [0]
    for b in sorted(boundary_votes.keys()):
        if b - splits[-1] < 2:
            # Keep the higher-voted boundary when two overlapping windows disagree by 1 event
            if len(splits) > 1 and boundary_votes[b] > boundary_votes.get(splits[-1], 0):
                splits[-1] = b
            continue
        splits.append(b)
    splits.append(n_events)

    out: list[WindowSceneSpec] = []
    for i in range(len(splits) - 1):
        s_pos = splits[i]
        e_pos = splits[i + 1] - 1
        if e_pos < s_pos:
            continue
        best_title = ""
        best_summary = ""
        best_overlap = -1
        for (sp, ep), (title, summary) in scene_descriptions.items():
            ov = min(e_pos, ep) - max(s_pos, sp) + 1
            if ov > best_overlap:
                best_overlap = ov
                best_title = title
                best_summary = summary
        out.append(
            WindowSceneSpec(
                start_pos=s_pos,
                end_pos=e_pos,
                title=best_title or f"Scene {len(out) + 1}",
                summary=best_summary,
            )
        )
    return out


def _fallback_group_window(window_events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not window_events:
        return []
    scenes: list[dict[str, Any]] = []
    # Split every ~6 events or on large gaps > 5s
    cur_start = window_events[0]["pos"]
    cur_summaries: list[str] = []
    for i, ev in enumerate(window_events):
        cur_summaries.append(ev["summary"])
        should_cut = False
        if i == len(window_events) - 1 or (ev["pos"] - cur_start + 1) >= 6 or (
            window_events[i + 1]["start_ms"] - ev["end_ms"]
        ) >= 5000:
            should_cut = True

        if should_cut:
            scenes.append(
                {
                    "start_pos": cur_start,
                    "end_pos": ev["pos"],
                    "title": f"Scene {len(scenes) + 1}",
                    "summary": " ".join(s for s in cur_summaries if s)[:600],
                }
            )
            if i + 1 < len(window_events):
                cur_start = window_events[i + 1]["pos"]
                cur_summaries = []
    return scenes


def _fallback_chapters_and_links(
    scenes: Sequence[dict[str, Any]],
    events_raw: Sequence[Event],
) -> dict[str, Any]:
    chapters: list[dict[str, Any]] = []
    if scenes:
        step = max(1, min(4, len(scenes)))
        for idx in range(0, len(scenes), step):
            chunk = scenes[idx : idx + step]
            chapters.append(
                {
                    "start_scene_idx": chunk[0]["scene_idx"],
                    "end_scene_idx": chunk[-1]["scene_idx"],
                    "title": f"Chapter {len(chapters) + 1}: {chunk[0]['title']}",
                    "summary": " ".join(c["summary"] for c in chunk if c["summary"])[:800],
                }
            )

    # Extract deterministic recurring_object links when entity keywords repeat across distant events
    token_events: dict[str, list[int]] = {}
    for pos, ev in enumerate(events_raw):
        cap = ev.caption_json if isinstance(ev.caption_json, dict) else {}
        for ent in cap.get("entities") or []:
            tok = str(ent).strip().lower()
            if len(tok) >= 3 and tok not in {"person", "man", "woman"}:
                token_events.setdefault(tok, []).append(pos)

    links: list[dict[str, Any]] = []
    for tok, positions in token_events.items():
        if len(positions) >= 2 and (positions[-1] - positions[0]) >= 2:
            links.append(
                {
                    "src_pos": positions[0],
                    "dst_pos": positions[-1],
                    "link_type": "recurring_object",
                    "evidence": f"Recurring entity '{tok}' appears at events {positions[0]} and {positions[-1]}",
                }
            )

    global_summary = " ".join(
        f"[{c['title']}] {c['summary']}" for c in chapters if c.get("summary")
    ).strip()[:1600]
    if not global_summary:
        global_summary = " ".join(s["summary"] for s in scenes if s.get("summary")).strip()[:1600]
    return {
        "chapters": chapters,
        "links": links,
        "global_summary": global_summary,
    }


async def run_stage6_hierarchy(
    session: AsyncSession,
    video_id: UUID,
    *,
    llm_client: HierarchyLLM | None = None,
    settings: Settings | None = None,
    manifest: ModelManifest | None = None,
    window_size: int = HAVEN_SCENE_WINDOW_SIZE,
    overlap: int = HAVEN_SCENE_WINDOW_OVERLAP,
    use_llm: bool = True,
) -> Stage6HierarchyResult:
    """Execute Stage 6A HAVEN overlapping scene grouping, sequential chapters, links & G_tilde."""
    cfg = settings or Settings()
    _ = manifest or manifest_from_settings(cfg)
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    events = list(
        (
            await session.scalars(
                select(Event)
                .where(Event.video_id == video_id, Event.is_idle.is_(False))
                .order_by(Event.event_idx.asc())
            )
        ).all()
    )

    # Reset existing hierarchy & links idempotently
    await session.execute(update(Event).where(Event.video_id == video_id).values(scene_id=None))
    await session.execute(delete(EventLink).where(EventLink.video_id == video_id))
    await session.execute(delete(Scene).where(Scene.video_id == video_id))
    await session.execute(delete(Chapter).where(Chapter.video_id == video_id))

    if not events:
        await session.execute(update(Video).where(Video.id == video_id).values(global_summary=""))
        return Stage6HierarchyResult(
            video_id=video_id, scenes=0, chapters=0, links=0, global_summary=""
        )

    event_summaries: list[dict[str, Any]] = []
    for pos, ev in enumerate(events):
        cap = ev.caption_json if isinstance(ev.caption_json, dict) else {}
        summary = (ev.combined_text or str(cap.get("visual_caption") or "")).strip()
        event_summaries.append(
            {
                "pos": pos,
                "event_id": ev.id,
                "start_ms": int(ev.span.lower or 0),
                "end_ms": int(ev.span.upper or 0),
                "summary": summary or f"Event {ev.event_idx or pos}",
            }
        )

    vlm_model = str(
        ((cfg.profile_data or {}).get("models") or {}).get("vlm") or DEFAULT_VLLM_MODEL
    )
    llm = llm_client or (
        VLLMHierarchyLLM(
            endpoint=str((cfg.profile_data or {}).get("vllm_endpoint") or DEFAULT_VLLM_ENDPOINT),
            model_name=vlm_model,
        )
        if use_llm
        else None
    )

    windows = build_event_windows(len(events), window_size=window_size, overlap=overlap)
    window_preds: list[tuple[int, int, Sequence[dict[str, Any]]]] = []
    for w_s, w_e in windows:
        slice_evs = event_summaries[w_s:w_e]
        raw_pred: list[dict[str, Any]] = []
        if llm is not None:
            try:
                raw_pred = await llm.group_scene_window(slice_evs)
            except (httpx.HTTPError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
                logger.debug("Scene window LLM fallback (%d..%d): %s", w_s, w_e, exc)
                raw_pred = []
        if not raw_pred:
            raw_pred = _fallback_group_window(slice_evs)
        window_preds.append((w_s, w_e, raw_pred))

    reconciled_scenes = reconcile_window_scenes(len(events), window_preds)
    scene_dicts: list[dict[str, Any]] = []
    scene_models: list[Scene] = []
    for idx, sc in enumerate(reconciled_scenes):
        s_ms = event_summaries[sc.start_pos]["start_ms"]
        e_ms = event_summaries[sc.end_pos]["end_ms"]
        summary_text = sc.summary or " ".join(
            event_summaries[p]["summary"] for p in range(sc.start_pos, sc.end_pos + 1)
        )[:600]
        sc_id = uuid.uuid4()
        model = Scene(
            id=sc_id,
            video_id=video_id,
            scene_idx=idx,
            span=ms_range(s_ms, max(s_ms + 1, e_ms)),
            title=sc.title[:255],
            summary=summary_text,
            metadata_json={"start_pos": sc.start_pos, "end_pos": sc.end_pos},
        )
        scene_models.append(model)
        scene_dicts.append(
            {
                "id": sc_id,
                "scene_idx": idx,
                "start_pos": sc.start_pos,
                "end_pos": sc.end_pos,
                "start_ms": s_ms,
                "end_ms": max(s_ms + 1, e_ms),
                "title": sc.title,
                "summary": summary_text,
            }
        )

    story_data: dict[str, Any] | None = None
    if llm is not None and scene_dicts:
        try:
            story_data = await llm.summarize_story_and_links(scene_dicts, event_summaries)
        except (httpx.HTTPError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
            logger.debug("Sequential story/links LLM fallback: %s", exc)
            story_data = None
    if not story_data:
        story_data = _fallback_chapters_and_links(scene_dicts, events)

    # Create Chapters & link Scenes -> Chapter
    raw_chapters = story_data.get("chapters") or []
    chapter_models: list[Chapter] = []
    scene_to_chapter: dict[int, UUID] = {}
    scenes_by_idx = {s["scene_idx"]: s for s in scene_dicts}

    for ch_idx, ch in enumerate(raw_chapters):
        s_sc = int(ch.get("start_scene_idx", 0))
        e_sc = int(ch.get("end_scene_idx", len(scene_dicts) - 1))
        included = [scenes_by_idx[i] for i in range(s_sc, e_sc + 1) if i in scenes_by_idx]
        if not included:
            continue
        ch_id = uuid.uuid4()
        c_start = included[0]["start_ms"]
        c_end = max(c_start + 1, included[-1]["end_ms"])
        chapter_models.append(
            Chapter(
                id=ch_id,
                video_id=video_id,
                chapter_idx=ch_idx,
                span=ms_range(c_start, c_end),
                title=str(ch.get("title") or f"Chapter {ch_idx + 1}")[:255],
                summary=str(ch.get("summary") or "")[:4000],
            )
        )
        for inc in included:
            scene_to_chapter[inc["scene_idx"]] = ch_id

    for ch_model in chapter_models:
        session.add(ch_model)
    await session.flush()

    for sc_model in scene_models:
        if sc_model.scene_idx is not None and sc_model.scene_idx in scene_to_chapter:
            sc_model.chapter_id = scene_to_chapter[sc_model.scene_idx]
        session.add(sc_model)
    await session.flush()

    # Bind events to their owning scenes
    for sc_info, sc_model in zip(scene_dicts, scene_models, strict=True):
        ev_ids = [
            events[p].id for p in range(sc_info["start_pos"], sc_info["end_pos"] + 1)
        ]
        if ev_ids:
            await session.execute(
                update(Event).where(Event.id.in_(ev_ids)).values(scene_id=sc_model.id)
            )

    # Persist EventLinks (deduped on src_event_id, dst_event_id, link_type)
    seen_links: set[tuple[UUID, UUID, str]] = set()
    link_rows: list[dict[str, Any]] = []
    for raw_lnk in story_data.get("links") or []:
        try:
            src_pos = int(raw_lnk["src_pos"])
            dst_pos = int(raw_lnk["dst_pos"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= src_pos < len(events) and 0 <= dst_pos < len(events)) or src_pos == dst_pos:
            continue
        src_id = events[src_pos].id
        dst_id = events[dst_pos].id
        ltype = str(raw_lnk.get("link_type") or "causal")[:64]
        key = (src_id, dst_id, ltype)
        if key in seen_links:
            continue
        seen_links.add(key)
        link_rows.append(
            {
                "video_id": video_id,
                "src_event_id": src_id,
                "dst_event_id": dst_id,
                "link_type": ltype,
                "evidence": str(raw_lnk.get("evidence") or "")[:1000],
                "confidence": 0.85,
            }
        )

    if link_rows:
        await bulk_upsert(session, EventLink, link_rows)

    global_summary = str(story_data.get("global_summary") or "").strip()
    await session.execute(
        update(Video).where(Video.id == video_id).values(global_summary=global_summary)
    )
    session.add(
        ModelRun(
            library_id=video.library_id,
            video_id=video.id,
            chunk_idx=0,
            stage="s6_hierarchy",
            model_name=vlm_model,
            status="success",
            metrics={
                "scenes": len(scene_models),
                "chapters": len(chapter_models),
                "links": len(link_rows),
            },
        )
    )
    await session.flush()

    return Stage6HierarchyResult(
        video_id=video_id,
        scenes=len(scene_models),
        chapters=len(chapter_models),
        links=len(link_rows),
        global_summary=global_summary,
    )


__all__ = [
    "HAVEN_SCENE_WINDOW_OVERLAP",
    "HAVEN_SCENE_WINDOW_SIZE",
    "Stage6HierarchyResult",
    "VLLMHierarchyLLM",
    "WindowSceneSpec",
    "build_event_windows",
    "reconcile_window_scenes",
    "run_stage6_hierarchy",
]
