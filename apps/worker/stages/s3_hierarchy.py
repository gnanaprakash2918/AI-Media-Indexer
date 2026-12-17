from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta
from itertools import combinations
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters import EmbeddingGemma2Adapter, MultimodalEmbedder
from apps.worker.adapters.vllm_client import _parse_json_payload, resolve_chat_completions_url
from apps.worker.cctv import (
    CCTVTrackPoint,
    evaluate_cctv_rules,
    extract_license_plates,
    parse_wall_clock_and_camera,
)
from packages.core.config import ModelManifest, Settings
from packages.core.db import (
    Appearance,
    CCTVRuleEvent,
    Chapter,
    EntityEdge,
    EntityTrack,
    Event,
    EventLink,
    ModelRun,
    Scene,
    StageRun,
    Video,
    VideoSummary,
)
from packages.core.vector import EventVectorPoint, QdrantVectorIndex, deterministic_point_id

logger = logging.getLogger(__name__)

HAVEN_WINDOW_SIZE = 24
HAVEN_WINDOW_OVERLAP = 3


class SceneSpec(BaseModel):
    start_pos: int
    end_pos: int
    title: str
    summary: str


class GlobalSummarySpec(BaseModel):
    global_summary: str = ""
    themes: list[str] = Field(default_factory=list)
    open_threads: list[str] = Field(default_factory=list)
    chapters: list[dict[str, Any]] = Field(default_factory=list)
    links: list[dict[str, Any]] = Field(default_factory=list)


class HierarchyLLMProtocol(Protocol):
    async def group_scenes(self, events_payload: list[dict[str, Any]]) -> list[SceneSpec]: ...
    async def summarize_global(self, scenes_payload: list[dict[str, Any]]) -> GlobalSummarySpec: ...


class VLLMHierarchyLLM:
    """Swappable Gemma 4 vLLM hierarchy builder for HAVEN Scene/Chapter/Global tiers."""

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

    async def _ask_json(self, system: str, user: str) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self._client is not None:
            r = await self._client.post(self.url, json=payload, headers=headers, timeout=45.0)
            r.raise_for_status()
            raw = str((r.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
        else:
            async with httpx.AsyncClient(timeout=45.0) as http:
                r = await http.post(self.url, json=payload, headers=headers)
                r.raise_for_status()
                raw = str((r.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
        return _parse_json_payload(raw)

    async def group_scenes(self, events_payload: list[dict[str, Any]]) -> list[SceneSpec]:
        if not events_payload:
            return []
        try:
            data = await self._ask_json(
                'Group consecutive events into narrative scenes. Return JSON: {"scenes": [{"start_pos": int, "end_pos": int, "title": str, "summary": str}]}.',
                json.dumps(events_payload),
            )
            return [SceneSpec.model_validate(s) for s in data.get("scenes", [])]
        except Exception:
            return [
                SceneSpec(
                    start_pos=0,
                    end_pos=len(events_payload) - 1,
                    title="Scene 1",
                    summary=" ".join(e.get("text", "") for e in events_payload)[:400],
                )
            ]

    async def summarize_global(self, scenes_payload: list[dict[str, Any]]) -> GlobalSummarySpec:
        if not scenes_payload:
            return GlobalSummarySpec()
        try:
            data = await self._ask_json(
                'Synthesize video chapters, global summary, themes, open threads, and setup/payoff links. Return JSON: {"global_summary": str, "themes": [str], "open_threads": [str], "chapters": [{"title": str, "summary": str, "start_ms": int, "end_ms": int}], "links": [{"source_idx": int, "target_idx": int, "link_type": str, "evidence": str}]}.',
                json.dumps(scenes_payload),
            )
            return GlobalSummarySpec.model_validate(data)
        except Exception:
            return GlobalSummarySpec(
                global_summary=" ".join(s.get("summary", "") for s in scenes_payload)[:800],
                chapters=[
                    {
                        "title": "Chapter 1",
                        "summary": " ".join(s.get("summary", "") for s in scenes_payload)[:400],
                        "start_ms": scenes_payload[0]["start_ms"],
                        "end_ms": scenes_payload[-1]["end_ms"],
                    }
                ],
            )


def build_entity_appearances_and_edges(
    tracks: Sequence[EntityTrack],
    *,
    merge_gap_ms: int = 2000,
    co_window_ms: int = 1000,
) -> tuple[list[tuple[uuid.UUID, int, int]], dict[tuple[uuid.UUID, uuid.UUID], tuple[int, int]]]:
    """Consolidate frame tracks into Appearance intervals and EntityEdge co-occurrences."""
    by_entity: dict[uuid.UUID, list[int]] = defaultdict(list)
    for trk in tracks:
        if trk.entity_id is not None:
            by_entity[trk.entity_id].append(trk.frame_ms)

    appearances: list[tuple[uuid.UUID, int, int]] = []
    for ent_id, times in by_entity.items():
        times.sort()
        s = times[0]
        e = times[0] + 500
        for t in times[1:]:
            if t - e <= merge_gap_ms:
                e = max(e, t + 500)
            else:
                appearances.append((ent_id, s, e))
                s = t
                e = t + 500
        appearances.append((ent_id, s, e))

    # Bucket frame timestamps to detect co-occurring entity pairs
    buckets: dict[int, set[uuid.UUID]] = defaultdict(set)
    for trk in tracks:
        if trk.entity_id is not None:
            buckets[trk.frame_ms // co_window_ms].add(trk.entity_id)

    edges: dict[tuple[uuid.UUID, uuid.UUID], tuple[int, int]] = {}
    for ents in buckets.values():
        if len(ents) < 2:
            continue
        for a, b in combinations(sorted(ents, key=str), 2):
            cnt, dur = edges.get((a, b), (0, 0))
            edges[(a, b)] = (cnt + 1, dur + co_window_ms)
    return appearances, edges


async def run_s3_hierarchy(
    session: AsyncSession,
    _object_store: Any,
    settings: Settings,
    run: StageRun,
    *,
    hierarchy_llm: HierarchyLLMProtocol | None = None,
    embedder: MultimodalEmbedder | None = None,
    vector_index: QdrantVectorIndex | None = None,
) -> dict[str, Any]:
    """Build HAVEN 4-tier hierarchy, PostgreSQL social graph, and optional CCTV rules."""
    t0 = time.perf_counter()
    video = await session.scalar(select(Video).where(Video.id == run.video_id))
    if video is None:
        raise ValueError(f"Video {run.video_id} not found")

    events = list(
        (
            await session.scalars(
                select(Event).where(Event.video_id == video.id).order_by(Event.start_ms.asc())
            )
        ).all()
    )
    tracks = list(
        (
            await session.scalars(
                select(EntityTrack)
                .where(EntityTrack.video_id == video.id)
                .order_by(EntityTrack.frame_ms.asc())
            )
        ).all()
    )

    manifest_hash = run.manifest_hash or ModelManifest.from_settings(settings).manifest_hash()
    active_llm = hierarchy_llm or VLLMHierarchyLLM(
        base_url=settings.vllm_base_url,
        model=settings.vllm_model,
        api_key=settings.vllm_api_key,
    )
    active_embedder = embedder or EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    active_qdrant = vector_index or QdrantVectorIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    owns_qdrant = vector_index is None

    try:
        # Clear previous hierarchy & graph outputs for idempotent replay
        for model_cls in (Scene, Chapter, EventLink, Appearance, EntityEdge, CCTVRuleEvent):
            await session.execute(delete(model_cls).where(model_cls.video_id == video.id))
        await session.execute(delete(VideoSummary).where(VideoSummary.video_id == video.id))

        # 1. Appearances & Social Co-occurrence Graph in PostgreSQL
        appearances, edges = build_entity_appearances_and_edges(tracks)
        for ent_id, s_ms, e_ms in appearances:
            session.add(
                Appearance(
                    entity_id=ent_id,
                    video_id=video.id,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    source="track",
                )
            )
        for (src_e, dst_e), (cnt, shared_ms) in edges.items():
            session.add(
                EntityEdge(
                    video_id=video.id,
                    source_entity_id=src_e,
                    target_entity_id=dst_e,
                    co_occurrence_count=cnt,
                    shared_duration_ms=shared_ms,
                )
            )

        # 2. HAVEN Windowed Scene Grouping
        scene_rows: list[Scene] = []
        if events:
            step = max(1, HAVEN_WINDOW_SIZE - HAVEN_WINDOW_OVERLAP)
            scene_idx = 0
            covered_until = -1
            for win_start in range(0, len(events), step):
                window = events[win_start : win_start + HAVEN_WINDOW_SIZE]
                ev_payload = [
                    {
                        "pos": i,
                        "start_ms": ev.start_ms,
                        "end_ms": ev.end_ms,
                        "text": (ev.caption or ev.transcript_text or ev.ocr_text or "")[:300],
                    }
                    for i, ev in enumerate(window)
                ]
                specs = await active_llm.group_scenes(ev_payload)
                for sp in specs:
                    s_pos = max(0, min(len(window) - 1, sp.start_pos))
                    e_pos = max(s_pos, min(len(window) - 1, sp.end_pos))
                    s_ms = window[s_pos].start_ms
                    e_ms = window[e_pos].end_ms
                    if e_ms <= covered_until:
                        continue
                    ent_ids = sorted(
                        {
                            str(ent_id)
                            for ent_id, a_s, a_e in appearances
                            if min(a_e, e_ms) > max(a_s, s_ms)
                        }
                    )
                    sc = Scene(
                        video_id=video.id,
                        scene_index=scene_idx,
                        title=sp.title[:512],
                        summary=sp.summary,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        entity_ids_json=ent_ids,
                        manifest_hash=manifest_hash,
                    )
                    session.add(sc)
                    scene_rows.append(sc)
                    covered_until = e_ms
                    scene_idx += 1

        # 3. Chapters, Global Summary (G_tilde) & EventLinks
        scenes_payload = [
            {
                "scene_index": sc.scene_index,
                "title": sc.title,
                "summary": sc.summary,
                "start_ms": sc.start_ms,
                "end_ms": sc.end_ms,
            }
            for sc in scene_rows
        ]
        global_spec = await active_llm.summarize_global(scenes_payload)
        chapter_rows: list[Chapter] = []
        for idx, ch in enumerate(global_spec.chapters):
            ch_row = Chapter(
                video_id=video.id,
                chapter_index=idx,
                title=str(ch.get("title", f"Chapter {idx + 1}"))[:512],
                summary=str(ch.get("summary", "")),
                start_ms=int(ch.get("start_ms", 0)),
                end_ms=int(ch.get("end_ms", max(1, video.duration_ms))),
                manifest_hash=manifest_hash,
            )
            session.add(ch_row)
            chapter_rows.append(ch_row)

        summary_row = VideoSummary(
            video_id=video.id,
            global_summary=global_spec.global_summary,
            themes_json=global_spec.themes,
            open_threads_json=global_spec.open_threads,
            manifest_hash=manifest_hash,
        )
        session.add(summary_row)

        for lnk in global_spec.links:
            s_idx = int(lnk.get("source_idx", -1))
            t_idx = int(lnk.get("target_idx", -1))
            if 0 <= s_idx < len(events) and 0 <= t_idx < len(events) and s_idx != t_idx:
                session.add(
                    EventLink(
                        video_id=video.id,
                        source_event_id=events[s_idx].id,
                        target_event_id=events[t_idx].id,
                        link_type=str(lnk.get("link_type", "setup_payoff")),
                        evidence=str(lnk.get("evidence", "")),
                    )
                )

        await session.flush()

        # 4. Embed Scene/Chapter/Global tiers into Qdrant (full 768-d)
        q_items: list[tuple[str, str, int, int, str]] = []
        for sc in scene_rows:
            txt = f"{sc.title}. {sc.summary}".strip()
            if txt:
                q_items.append(("scene", str(sc.id), sc.start_ms, sc.end_ms, txt))
        for ch in chapter_rows:
            txt = f"{ch.title}. {ch.summary}".strip()
            if txt:
                q_items.append(("chapter", str(ch.id), ch.start_ms, ch.end_ms, txt))
        if summary_row.global_summary:
            q_items.append(
                ("global", str(video.id), 0, max(1, video.duration_ms), summary_row.global_summary)
            )

        if q_items:
            vecs = await active_embedder.embed_texts([item[4] for item in q_items])
            pts = [
                EventVectorPoint(
                    point_id=deterministic_point_id(video.id, lvl, item_id),
                    video_id=str(video.id),
                    event_id=item_id,
                    level=lvl,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    best_frame_ms=(s_ms + e_ms) // 2,
                    domain=video.domain,
                    language=video.language or "en",
                    manifest_hash=manifest_hash,
                    vectors={"text": vecs[i].tolist(), "fused": vecs[i].tolist()},
                )
                for i, (lvl, item_id, s_ms, e_ms, _) in enumerate(q_items)
            ]
            await active_qdrant.ensure_collection()
            await active_qdrant.upsert_points(pts)

        # 5. CCTV Analytics Profile (when domain == cctv or profile enables cctv)
        profile = settings.load_profile()
        cctv_cfg = profile.get("cctv", {})
        cctv_alerts_count = 0
        if video.domain == "cctv" or bool(cctv_cfg.get("enabled", False)):
            clocks: list[str] = []
            all_ocr: list[str] = []
            for ev in events:
                if ev.ocr_text:
                    all_ocr.append(ev.ocr_text)
                clocks.extend(ev.metadata_json.get("clock_readings") or [])
            wall_origin, cam_id = parse_wall_clock_and_camera(video.title, ocr_clocks=clocks)
            cctv_pts = [
                CCTVTrackPoint(
                    track_id=t.track_id,
                    label=t.label,
                    frame_ms=t.frame_ms,
                    x1=t.x1,
                    y1=t.y1,
                    x2=t.x2,
                    y2=t.y2,
                )
                for t in tracks
            ]
            alerts = evaluate_cctv_rules(cctv_pts, cctv_cfg.get("rules") or {})
            for al in alerts:
                w_start = wall_origin + timedelta(milliseconds=al.start_ms) if wall_origin else None
                w_end = wall_origin + timedelta(milliseconds=al.end_ms) if wall_origin else None
                session.add(
                    CCTVRuleEvent(
                        video_id=video.id,
                        camera_id=cam_id,
                        rule_type=al.rule_type,
                        track_id=al.track_id,
                        wall_clock_start=w_start,
                        wall_clock_end=w_end,
                        start_ms=al.start_ms,
                        end_ms=al.end_ms,
                        confidence=al.confidence,
                        metadata_json=al.metadata,
                    )
                )
                cctv_alerts_count += 1
            if cctv_cfg.get("license_plate_ocr", True):
                for plate in extract_license_plates(" ".join(all_ocr)):
                    session.add(
                        CCTVRuleEvent(
                            video_id=video.id,
                            camera_id=cam_id,
                            rule_type="plate_detected",
                            track_id="ocr",
                            wall_clock_start=wall_origin,
                            wall_clock_end=wall_origin,
                            start_ms=0,
                            end_ms=max(1, video.duration_ms),
                            metadata_json={"plate": plate},
                        )
                    )
                    cctv_alerts_count += 1

        await session.execute(update(Video).where(Video.id == video.id).values(status="indexed"))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        session.add(
            ModelRun(
                video_id=video.id,
                stage="s3_hierarchy",
                manifest_hash=manifest_hash,
                model_name=settings.vllm_model,
                duration_ms=elapsed_ms,
                items_processed=len(scene_rows) + len(chapter_rows),
            )
        )
        return {
            "scenes": len(scene_rows),
            "chapters": len(chapter_rows),
            "appearances": len(appearances),
            "entity_edges": len(edges),
            "cctv_alerts": cctv_alerts_count,
            "duration_ms": elapsed_ms,
        }
    finally:
        if owns_qdrant:
            await active_qdrant.close()
