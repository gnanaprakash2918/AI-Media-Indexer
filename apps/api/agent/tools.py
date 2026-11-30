from __future__ import annotations

import asyncio
import io
import logging
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import httpx
from qdrant_client import models
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.worker.adapters.vllm import (
    DEFAULT_VLLM_ENDPOINT,
    DEFAULT_VLLM_MODEL,
    _encode_frame_data_url,
    _resolve_chat_completions_url,
)
from apps.worker.stages._common import spans_overlap
from apps.worker.stages.s5_entity_cohesion import (
    DEFAULT_ENTITY_K1,
    DEFAULT_ENTITY_K2,
    two_stage_entity_lookup,
)
from packages.core.config import Settings
from packages.core.db.models import (
    CanonicalEntity,
    Chapter,
    EntityEventCaption,
    Event,
    OcrSpan,
    Scene,
    TranscriptSegment,
    Video,
)
from packages.core.db.session import session_scope
from packages.core.ports import ObjectStore
from packages.core.vector.qdrant_index import (
    DEFAULT_RESCORE_OVERSAMPLING,
    QdrantVectorIndex,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS = 50_000
DEFAULT_MAX_VISUAL_INSPECT_FRAMES = 50


class AgentVLMBridge(Protocol):
    async def ask_frames(self, question: str, frames: Sequence[bytes]) -> str: ...

    async def ask_text(self, prompt: str) -> str: ...


class VLLMAgentBridge:
    """Async OpenAI-compatible vLLM client used by HAVEN browse, re-caption, and visual_inspect."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_VLLM_ENDPOINT,
        model_name: str = DEFAULT_VLLM_MODEL,
        timeout_s: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.completions_url = _resolve_chat_completions_url(endpoint)
        self.model_name = model_name
        self.timeout_s = timeout_s
        self._client = client

    async def _post(self, messages: list[dict[str, Any]]) -> str:
        payload = {"model": self.model_name, "messages": messages, "temperature": 0.1}
        if self._client is not None:
            resp = await self._client.post(self.completions_url, json=payload, timeout=self.timeout_s)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.completions_url, json=payload)
        resp.raise_for_status()
        body = resp.json()
        return str(body["choices"][0]["message"]["content"]).strip()

    async def ask_frames(self, question: str, frames: Sequence[bytes]) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": question}]
        for frame in list(frames)[:DEFAULT_MAX_VISUAL_INSPECT_FRAMES]:
            content.append({"type": "image_url", "image_url": {"url": _encode_frame_data_url(frame)}})
        return await self._post([{"role": "user", "content": content}])

    async def ask_text(self, prompt: str) -> str:
        return await self._post([{"role": "user", "content": prompt}])


def _format_ms(ms: int) -> str:
    total = max(0, int(ms))
    h, rem = divmod(total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def _parse_ranges(raw_ranges: Any) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not raw_ranges:
        return out
    for item in raw_ranges:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s_ms, e_ms = int(item[0]), int(item[1])
        elif isinstance(item, dict) and "start_ms" in item and "end_ms" in item:
            s_ms, e_ms = int(item["start_ms"]), int(item["end_ms"])
        else:
            continue
        if e_ms > s_ms >= 0:
            out.append((s_ms, e_ms))
    return out


def _matches_any_range(start_ms: int, end_ms: int, ranges: Sequence[tuple[int, int]]) -> bool:
    if not ranges:
        return True
    return any(spans_overlap(start_ms, end_ms, rs, re) for rs, re in ranges)


def _decode_interval_frames_sync(
    proxy_path: Path,
    ranges: Sequence[tuple[int, int]],
    *,
    fps: float = 1.0,
    max_frames: int = DEFAULT_MAX_VISUAL_INSPECT_FRAMES,
) -> list[tuple[int, bytes]]:
    """Decode up to `max_frames` JPEG/WebP frames inside `ranges` from `proxy.mp4` via PyAV."""
    if not ranges:
        return []
    import av
    from PIL import Image

    # Build evenly spaced target timestamps across all requested intervals
    total_ms = sum(max(1, e - s) for s, e in ranges)
    step_ms = max(int(1000.0 / max(0.1, fps)), math.ceil(total_ms / max(1, max_frames)))
    targets: list[int] = []
    for s_ms, e_ms in sorted(ranges):
        cur = s_ms
        while cur < e_ms and len(targets) < max_frames:
            targets.append(cur)
            cur += step_ms
    targets = sorted(set(targets))[:max_frames]
    if not targets:
        return []

    out: list[tuple[int, bytes]] = []
    with av.open(str(proxy_path)) as container:
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        if targets[0] > 500 and stream.time_base is not None:
            seek_pts = int((targets[0] / 1000.0) / float(stream.time_base))
            container.seek(max(0, seek_pts), stream=stream, backward=True, any_frame=False)
        vid_fps = float(stream.average_rate) if stream.average_rate else 30.0
        t_idx = 0
        for idx, frame in enumerate(container.decode(stream)):
            if frame.pts is not None and stream.time_base is not None:
                pts_ms = max(0, round(float(frame.pts * stream.time_base) * 1000))
            else:
                pts_ms = round(idx * 1000.0 / max(1e-3, vid_fps))

            while t_idx < len(targets) and abs(pts_ms - targets[t_idx]) <= max(400, step_ms // 2):
                rgb = frame.to_ndarray(format="rgb24")
                buf = io.BytesIO()
                Image.fromarray(rgb, mode="RGB").save(buf, format="WEBP", quality=78)
                out.append((targets[t_idx], buf.getvalue()))
                t_idx += 1
                if len(out) >= max_frames:
                    return out
            while t_idx < len(targets) and pts_ms > targets[t_idx] + max(400, step_ms // 2):
                t_idx += 1
            if t_idx >= len(targets):
                break
    return out


@dataclass(slots=True)
class HAVENToolContext:
    """Shared dependencies and per-session guardrail tracking for HAVEN's 7 tools."""

    session_factory: async_sessionmaker[AsyncSession]
    library_id: UUID
    video_id: UUID | None = None
    object_store: ObjectStore | None = None
    qdrant_index: QdrantVectorIndex | None = None
    bge_adapter: Any | None = None
    siglip_text_encoder: Any | None = None
    vlm_bridge: AgentVLMBridge | None = None
    settings: Settings = field(default_factory=Settings)

    # Guardrail runtime tracking across agent turns
    caption_misses: int = 0
    inspected_caption_ranges: list[tuple[int, int]] = field(default_factory=list)
    visual_confirmed: bool = False


class HAVENToolset:
    """Implementation of HAVEN's 7 multi-granularity video reasoning tools."""

    def __init__(self, ctx: HAVENToolContext) -> None:
        self.ctx = ctx

    async def _resolve_video_id(self, video_id: str | UUID | None = None) -> UUID | None:
        if video_id is not None:
            return UUID(str(video_id))
        if self.ctx.video_id is not None:
            return self.ctx.video_id
        async with session_scope(self.ctx.session_factory) as session:
            return await session.scalar(
                select(Video.id)
                .where(Video.library_id == self.ctx.library_id)
                .order_by(Video.created_at.desc())
                .limit(1)
            )

    async def global_scene_browse_tool(
        self, query: str, video_id: str | None = None
    ) -> dict[str, Any]:
        """Browse S_tilde scenes & G_tilde summary to locate candidate storylines + timestamps."""
        target_vid = await self._resolve_video_id(video_id)
        async with session_scope(self.ctx.session_factory) as session:
            stmt_v = select(Video).where(Video.library_id == self.ctx.library_id)
            if target_vid is not None:
                stmt_v = stmt_v.where(Video.id == target_vid)
            videos = list((await session.scalars(stmt_v)).all())
            vid_ids = [v.id for v in videos]
            scenes = (
                list(
                    (
                        await session.scalars(
                            select(Scene)
                            .where(Scene.video_id.in_(vid_ids))
                            .order_by(Scene.scene_idx.asc(), func.lower(Scene.span).asc())
                        )
                    ).all()
                )
                if vid_ids
                else []
            )
            chapters = (
                list(
                    (
                        await session.scalars(
                            select(Chapter)
                            .where(Chapter.video_id.in_(vid_ids))
                            .order_by(Chapter.chapter_idx.asc())
                        )
                    ).all()
                )
                if vid_ids
                else []
            )

        q_tokens = {w for w in query.lower().split() if len(w) >= 2}
        scene_items: list[dict[str, Any]] = []
        for sc in scenes:
            s_ms = int(sc.span.lower or 0)
            e_ms = int(sc.span.upper or 0)
            text_blob = f"{sc.title or ''} {sc.summary or ''}".lower()
            overlap = sum(1 for tok in q_tokens if tok in text_blob)
            score = overlap / max(1, len(q_tokens))
            scene_items.append(
                {
                    "video_id": str(sc.video_id),
                    "scene_idx": sc.scene_idx,
                    "title": sc.title or f"Scene {sc.scene_idx}",
                    "summary": sc.summary,
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "timecode": f"{_format_ms(s_ms)} - {_format_ms(e_ms)}",
                    "score": round(score, 4),
                }
            )
        scene_items.sort(key=lambda x: (-x["score"], x["start_ms"]))

        llm_note = ""
        if self.ctx.vlm_bridge is not None and scene_items:
            try:
                outline = "\n".join(
                    f"- [{s['start_ms']}..{s['end_ms']}ms] {s['title']}: {s['summary'][:200]}"
                    for s in scene_items[:24]
                )
                llm_note = await self.ctx.vlm_bridge.ask_text(
                    f"Query: {query}\nScenes:\n{outline}\n\n"
                    "Identify which timestamps and storylines best match the query concisely."
                )
            except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
                logger.debug("global_scene_browse_tool LLM fallback: %s", exc)

        return {
            "tool": "global_scene_browse_tool",
            "global_summaries": [
                {"video_id": str(v.id), "title": v.title, "global_summary": v.global_summary or ""}
                for v in videos
            ],
            "chapters": [
                {
                    "title": ch.title,
                    "summary": ch.summary,
                    "start_ms": int(ch.span.lower or 0),
                    "end_ms": int(ch.span.upper or 0),
                }
                for ch in chapters
            ],
            "storylines": scene_items[:12],
            "analysis": llm_note,
        }

    async def entity_search_tool(
        self,
        query: str,
        *,
        k1: int = DEFAULT_ENTITY_K1,
        k2: int = DEFAULT_ENTITY_K2,
        recaption: bool = True,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """Two-stage entity retrieval (K1=20 entities_global -> K2=16 entities_events) + 1 fps re-captioning."""
        target_vid = await self._resolve_video_id(video_id)
        entity_ids: list[str] = []
        raw_hits: list[dict[str, Any]] = []

        if self.ctx.qdrant_index is not None and self.ctx.bge_adapter is not None:
            entity_ids, raw_hits = await two_stage_entity_lookup(
                self.ctx.qdrant_index,
                self.ctx.bge_adapter,
                library_id=self.ctx.library_id,
                query=query,
                video_id=target_vid,
                k1=k1,
                k2=k2,
            )

        # Hydrate details from Postgres (and fallback to SQL trigram/ILIKE if Qdrant empty/unavailable)
        async with session_scope(self.ctx.session_factory) as session:
            ent_stmt = select(CanonicalEntity).where(
                CanonicalEntity.library_id == self.ctx.library_id
            )
            if target_vid is not None:
                ent_stmt = ent_stmt.where(
                    (CanonicalEntity.video_id == target_vid) | (CanonicalEntity.video_id.is_(None))
                )
            if entity_ids:
                ent_stmt = ent_stmt.where(
                    CanonicalEntity.entity_id.in_([UUID(e) for e in entity_ids])
                )
            entities = list((await session.scalars(ent_stmt)).all())

            if not entity_ids and entities:
                q_toks = [t for t in query.lower().split() if len(t) >= 2]
                scored_ents = []
                for e in entities:
                    blob = f"{e.name} {' '.join(e.aliases or [])} {e.summary}".lower()
                    score = sum(1 for t in q_toks if t in blob)
                    if score > 0 or not q_toks:
                        scored_ents.append((score, e))
                scored_ents.sort(key=lambda x: -x[0])
                entities = [e for _, e in scored_ents[:k1]]
                entity_ids = [str(e.entity_id) for e in entities]

            eec_rows: list[tuple[EntityEventCaption, Event]] = []
            if entity_ids:
                stmt_eec = (
                    select(EntityEventCaption, Event)
                    .join(Event, EntityEventCaption.event_id == Event.id)
                    .where(EntityEventCaption.entity_id.in_([UUID(e) for e in entity_ids]))
                    .order_by(func.lower(Event.span).asc())
                    .limit(k2)
                )
                if target_vid is not None:
                    stmt_eec = stmt_eec.where(Event.video_id == target_vid)
                eec_rows = [(r[0], r[1]) for r in (await session.execute(stmt_eec)).all()]

            vid_proxy_map: dict[UUID, str] = {}
            if recaption and eec_rows and self.ctx.vlm_bridge is not None and self.ctx.object_store is not None:
                vid_set = {ev.video_id for _, ev in eec_rows}
                for v in (await session.scalars(select(Video).where(Video.id.in_(vid_set)))).all():
                    if v.proxy_key:
                        vid_proxy_map[v.id] = v.proxy_key

        matched_events: list[dict[str, Any]] = []
        for eec, ev in eec_rows:
            s_ms = int(ev.span.lower or 0)
            e_ms = int(ev.span.upper or 0)
            qa_caption = ""
            if (
                recaption
                and self.ctx.vlm_bridge is not None
                and self.ctx.object_store is not None
                and ev.video_id in vid_proxy_map
                and len(matched_events) < 4
            ):
                # HAVEN App. A: query-aware re-captioning at 1 fps
                try:
                    with tempfile.TemporaryDirectory(prefix="haven_recap_") as tmp_dir:
                        lp = Path(tmp_dir) / "proxy.mp4"
                        await _fetch_object_to_path(self.ctx.object_store, vid_proxy_map[ev.video_id], lp)
                        frames = await asyncio.to_thread(
                            _decode_interval_frames_sync,
                            lp,
                            [(s_ms, min(e_ms, s_ms + DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS))],
                            fps=1.0,
                            max_frames=16,
                        )
                    if frames:
                        qa_caption = await self.ctx.vlm_bridge.ask_frames(
                            f"Describe ONLY facts relevant to '{query}' for this entity ({eec.focused_caption}).",
                            [fb for _, fb in frames],
                        )
                except (FileNotFoundError, OSError, httpx.HTTPError, RuntimeError, ValueError) as exc:
                    logger.debug("Query-aware recaption skipped: %s", exc)

            matched_events.append(
                {
                    "video_id": str(ev.video_id),
                    "event_id": str(ev.id),
                    "entity_id": str(eec.entity_id),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "timecode": f"{_format_ms(s_ms)} - {_format_ms(e_ms)}",
                    "focused_caption": eec.focused_caption,
                    "query_aware_caption": qa_caption or None,
                }
            )

        return {
            "tool": "entity_search_tool",
            "k1": k1,
            "k2": k2,
            "matched_entities": [
                {
                    "entity_id": str(e.entity_id),
                    "name": e.name,
                    "entity_type": e.entity_type,
                    "aliases": e.aliases,
                    "summary": e.summary,
                }
                for e in entities[:k1]
            ],
            "events": matched_events,
            "qdrant_hits": len(raw_hits),
        }

    async def clip_caption_search_wtime_tool(
        self,
        query: str,
        ranges: list[list[int]] | None = None,
        *,
        limit: int = 10,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """BGE-M3 cosine search over events.combined_text filtered by time ranges."""
        target_vid = await self._resolve_video_id(video_id)
        parsed_ranges = _parse_ranges(ranges)
        hits: list[dict[str, Any]] = []

        if (
            self.ctx.qdrant_index is not None
            and self.ctx.bge_adapter is not None
            and await self.ctx.qdrant_index.client.collection_exists("segments")
        ):
            encoded = await self.ctx.bge_adapter.encode_hybrid([query])
            dense_q = [float(x) for x in encoded.dense[0].tolist()]
            must_conds: list[models.Condition] = [
                models.FieldCondition(
                    key="library_id", match=models.MatchValue(value=str(self.ctx.library_id))
                ),
                models.FieldCondition(key="level", match=models.MatchValue(value="event")),
            ]
            if target_vid is not None:
                must_conds.append(
                    models.FieldCondition(
                        key="video_id", match=models.MatchValue(value=str(target_vid))
                    )
                )
            resp = await self.ctx.qdrant_index.client.query_points(
                collection_name="segments",
                query=dense_q,
                using="bge_m3",
                query_filter=models.Filter(must=must_conds),
                limit=max(limit * 3, 24),
                with_payload=True,
                search_params=models.SearchParams(
                    quantization=models.QuantizationSearchParams(
                        rescore=True, oversampling=DEFAULT_RESCORE_OVERSAMPLING
                    )
                ),
            )
            for pt in resp.points:
                pl = dict(pt.payload or {})
                s_ms, e_ms = int(pl.get("start_ms") or 0), int(pl.get("end_ms") or 0)
                if not _matches_any_range(s_ms, e_ms, parsed_ranges):
                    continue
                hits.append(
                    {
                        "video_id": str(pl.get("video_id")),
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "score": float(pt.score),
                        "text": "",
                    }
                )
                if len(hits) >= limit:
                    break

        # Hydrate text or run Postgres FTS/trigram fallback when Qdrant absent or empty
        async with session_scope(self.ctx.session_factory) as session:
            stmt = select(Event).where(Event.video_id == target_vid) if target_vid else select(Event).join(Video).where(Video.library_id == self.ctx.library_id)
            events = list((await session.scalars(stmt.where(Event.is_idle.is_(False)))).all())

        if hits:
            for h in hits:
                match = next(
                    (
                        ev
                        for ev in events
                        if str(ev.video_id) == h["video_id"]
                        and int(ev.span.lower or 0) == h["start_ms"]
                    ),
                    None,
                )
                if match is not None:
                    h["event_id"] = str(match.id)
                    h["text"] = match.combined_text
        else:
            q_toks = {w for w in query.lower().split() if len(w) >= 2}
            for ev in events:
                s_ms, e_ms = int(ev.span.lower or 0), int(ev.span.upper or 0)
                if not _matches_any_range(s_ms, e_ms, parsed_ranges):
                    continue
                txt = (ev.combined_text or "").strip()
                txt_l = txt.lower()
                overlap = sum(1 for t in q_toks if t in txt_l)
                if overlap > 0:
                    hits.append(
                        {
                            "video_id": str(ev.video_id),
                            "event_id": str(ev.id),
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "score": round(overlap / max(1, len(q_toks)), 4),
                            "text": txt,
                        }
                    )
            hits.sort(key=lambda x: -x["score"])
            hits = hits[:limit]

        is_miss = len(hits) == 0
        if is_miss:
            self.ctx.caption_misses += 1
        else:
            self.ctx.caption_misses = 0

        return {
            "tool": "clip_caption_search_wtime_tool",
            "hits": hits,
            "miss": is_miss,
            "consecutive_caption_misses": self.ctx.caption_misses,
        }

    async def clip_visual_search_wtime_tool(
        self,
        query: str,
        ranges: list[list[int]] | None = None,
        *,
        limit: int = 10,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """SigLIP cross-modal visual search filtered by time ranges."""
        target_vid = await self._resolve_video_id(video_id)
        parsed_ranges = _parse_ranges(ranges)
        hits: list[dict[str, Any]] = []

        if (
            self.ctx.qdrant_index is not None
            and self.ctx.siglip_text_encoder is not None
            and await self.ctx.qdrant_index.client.collection_exists("segments")
        ):
            vecs = await self.ctx.siglip_text_encoder.encode_text([query])
            if vecs and vecs[0]:
                must_conds: list[models.Condition] = [
                    models.FieldCondition(
                        key="library_id", match=models.MatchValue(value=str(self.ctx.library_id))
                    ),
                    models.FieldCondition(key="level", match=models.MatchValue(value="event")),
                ]
                if target_vid is not None:
                    must_conds.append(
                        models.FieldCondition(
                            key="video_id", match=models.MatchValue(value=str(target_vid))
                        )
                    )
                resp = await self.ctx.qdrant_index.client.query_points(
                    collection_name="segments",
                    query=[float(x) for x in vecs[0]],
                    using="siglip",
                    query_filter=models.Filter(must=must_conds),
                    limit=max(limit * 3, 24),
                    with_payload=True,
                )
                for pt in resp.points:
                    pl = dict(pt.payload or {})
                    s_ms, e_ms = int(pl.get("start_ms") or 0), int(pl.get("end_ms") or 0)
                    if not _matches_any_range(s_ms, e_ms, parsed_ranges):
                        continue
                    hits.append(
                        {
                            "video_id": str(pl.get("video_id")),
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "score": float(pt.score),
                        }
                    )
                    if len(hits) >= limit:
                        break

        if not hits:
            # SQL fallback returning visual candidate spans inside `ranges`
            async with session_scope(self.ctx.session_factory) as session:
                stmt = select(Event).where(Event.video_id == target_vid) if target_vid else select(Event).join(Video).where(Video.library_id == self.ctx.library_id)
                evs = list((await session.scalars(stmt.where(Event.is_idle.is_(False)))).all())
            for ev in evs:
                s_ms, e_ms = int(ev.span.lower or 0), int(ev.span.upper or 0)
                if not _matches_any_range(s_ms, e_ms, parsed_ranges):
                    continue
                cap = ev.caption_json if isinstance(ev.caption_json, dict) else {}
                vis_cap = str(cap.get("visual_caption") or ev.combined_text or "").strip()
                if ev.keyframe_keys or vis_cap:
                    hits.append(
                        {
                            "video_id": str(ev.video_id),
                            "event_id": str(ev.id),
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "score": 0.4,
                            "visual_caption": vis_cap,
                        }
                    )
                if len(hits) >= limit:
                    break

        return {"tool": "clip_visual_search_wtime_tool", "hits": hits}

    async def clip_caption_inspect_tool(
        self,
        ranges: list[list[int]],
        *,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """Direct SQL fetch of captions, OCR spans, speaker turns & transcripts for intervals."""
        target_vid = await self._resolve_video_id(video_id)
        parsed = _parse_ranges(ranges)
        if not parsed:
            return {"tool": "clip_caption_inspect_tool", "error": "Provide at least one [start_ms, end_ms] range."}

        self.ctx.inspected_caption_ranges.extend(parsed)
        async with session_scope(self.ctx.session_factory) as session:
            ev_q = select(Event).where(Event.video_id == target_vid) if target_vid else select(Event).join(Video).where(Video.library_id == self.ctx.library_id)
            events = list((await session.scalars(ev_q.order_by(func.lower(Event.span).asc()))).all())

            tr_q = select(TranscriptSegment).where(TranscriptSegment.video_id == target_vid) if target_vid else select(TranscriptSegment).join(Video).where(Video.library_id == self.ctx.library_id)
            transcripts = list((await session.scalars(tr_q.order_by(func.lower(TranscriptSegment.span).asc()))).all())

            ocr_q = select(OcrSpan).where(OcrSpan.video_id == target_vid) if target_vid else select(OcrSpan).join(Video).where(Video.library_id == self.ctx.library_id)
            ocr_spans = list((await session.scalars(ocr_q.order_by(func.lower(OcrSpan.span).asc()))).all())

        items: list[dict[str, Any]] = []
        for s_ms, e_ms in parsed:
            evs_in = [
                {
                    "event_id": str(ev.id),
                    "start_ms": int(ev.span.lower or 0),
                    "end_ms": int(ev.span.upper or 0),
                    "combined_text": ev.combined_text,
                    "caption_json": ev.caption_json,
                }
                for ev in events
                if spans_overlap(s_ms, e_ms, int(ev.span.lower or 0), int(ev.span.upper or 0))
            ]
            tr_in = [
                {
                    "start_ms": int(tr.span.lower or 0),
                    "end_ms": int(tr.span.upper or 0),
                    "speaker": tr.speaker_label,
                    "text": tr.text,
                }
                for tr in transcripts
                if spans_overlap(s_ms, e_ms, int(tr.span.lower or 0), int(tr.span.upper or 0))
            ]
            ocr_in = [
                {"start_ms": int(o.span.lower or 0), "kind": o.kind, "text": o.text}
                for o in ocr_spans
                if spans_overlap(s_ms, e_ms, int(o.span.lower or 0), int(o.span.upper or 0))
            ]
            items.append(
                {
                    "range": [s_ms, e_ms],
                    "events": evs_in,
                    "transcripts": tr_in,
                    "ocr": ocr_in,
                }
            )
        return {"tool": "clip_caption_inspect_tool", "intervals": items}

    async def visual_inspect_tool(
        self,
        question: str,
        ranges: list[list[int]],
        *,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """Decode up to 50 frames inside < 50s intervals from proxy.mp4 and query VLM for confirmation."""
        parsed = _parse_ranges(ranges)
        if not parsed:
            return {"tool": "visual_inspect_tool", "error": "Provide at least one [start_ms, end_ms] range."}

        too_long = [r for r in parsed if (r[1] - r[0]) > DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS]
        if too_long:
            return {
                "tool": "visual_inspect_tool",
                "error": (
                    f"Range {too_long[0]} exceeds 50000 ms (50 s). "
                    "Call clip_caption_inspect_tool first to narrow down sub-intervals < 50 s."
                ),
            }

        target_vid = await self._resolve_video_id(video_id)
        async with session_scope(self.ctx.session_factory) as session:
            video = await session.get(Video, target_vid) if target_vid else None
            events = (
                list(
                    (
                        await session.scalars(
                            select(Event)
                            .where(Event.video_id == target_vid)
                            .order_by(func.lower(Event.span).asc())
                        )
                    ).all()
                )
                if target_vid
                else []
            )

        decoded_frames: list[tuple[int, bytes]] = []
        if video is not None and video.proxy_key and self.ctx.object_store is not None:
            try:
                with tempfile.TemporaryDirectory(prefix="haven_vis_") as tmp_dir:
                    lp = Path(tmp_dir) / "proxy.mp4"
                    await _fetch_object_to_path(self.ctx.object_store, video.proxy_key, lp)
                    decoded_frames = await asyncio.to_thread(
                        _decode_interval_frames_sync,
                        lp,
                        parsed,
                        fps=1.0,
                        max_frames=DEFAULT_MAX_VISUAL_INSPECT_FRAMES,
                    )
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                logger.debug("visual_inspect_tool proxy decode fallback: %s", exc)

        # Fallback to stored event keyframes if proxy decode yielded none
        if not decoded_frames and self.ctx.object_store is not None:
            for ev in events:
                es, ee = int(ev.span.lower or 0), int(ev.span.upper or 0)
                if not _matches_any_range(es, ee, parsed):
                    continue
                for kf_key in ev.keyframe_keys or []:
                    try:
                        decoded_frames.append((es, await self.ctx.object_store.get_object(kf_key)))
                    except (FileNotFoundError, OSError) as exc:
                        logger.debug("Keyframe %s unavailable: %s", kf_key, exc)
                        continue
                    if len(decoded_frames) >= DEFAULT_MAX_VISUAL_INSPECT_FRAMES:
                        break
                if len(decoded_frames) >= DEFAULT_MAX_VISUAL_INSPECT_FRAMES:
                    break

        vlm_answer = ""
        if self.ctx.vlm_bridge is not None:
            try:
                if decoded_frames:
                    vlm_answer = await self.ctx.vlm_bridge.ask_frames(
                        question, [fb for _, fb in decoded_frames]
                    )
                else:
                    # Text caption fallback if video media is mock/no frames on disk
                    snippets = [
                        f"[{ev.span.lower}..{ev.span.upper}ms] {ev.combined_text}"
                        for ev in events
                        if _matches_any_range(int(ev.span.lower or 0), int(ev.span.upper or 0), parsed)
                    ]
                    vlm_answer = await self.ctx.vlm_bridge.ask_text(
                        f"Question: {question}\nEvidence:\n" + "\n".join(snippets)
                    )
            except (httpx.HTTPError, RuntimeError, ValueError, OSError) as exc:
                vlm_answer = f"VLM error: {exc}"

        self.ctx.visual_confirmed = True
        return {
            "tool": "visual_inspect_tool",
            "question": question,
            "ranges": [[s, e] for s, e in parsed],
            "frames_decoded": len(decoded_frames),
            "observation": vlm_answer or "Visual inspection completed over interval frames.",
        }

    def finish(
        self,
        answer: str,
        citations: Sequence[dict[str, Any]] | None = None,
        *,
        default_video_id: UUID | None = None,
    ) -> dict[str, Any]:
        """Return concise grounded answer with clickable millisecond deep links."""
        normalized_cites: list[dict[str, Any]] = []
        for cit in citations or []:
            if not isinstance(cit, dict):
                continue
            vid = str(cit.get("video_id") or default_video_id or self.ctx.video_id or "")
            s_ms = int(cit.get("start_ms", 0))
            e_ms = max(s_ms, int(cit.get("end_ms", s_ms)))
            url = f"/?v={vid}&t={s_ms}-{e_ms}" if vid else f"/?t={s_ms}-{e_ms}"
            normalized_cites.append(
                {
                    "video_id": vid,
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "timecode": f"{_format_ms(s_ms)} - {_format_ms(e_ms)}",
                    "label": str(cit.get("label") or f"{_format_ms(s_ms)} - {_format_ms(e_ms)}"),
                    "url": url,
                }
            )
        return {
            "tool": "finish",
            "answer": answer.strip(),
            "citations": normalized_cites,
        }


async def _fetch_object_to_path(object_store: ObjectStore, key: str, dest: Path) -> None:
    get_file_fn = getattr(object_store, "get_file", None)
    if callable(get_file_fn):
        await get_file_fn(key, dest)
        return
    data = await object_store.get_object(key)
    await asyncio.to_thread(dest.write_bytes, data)


__all__ = [
    "DEFAULT_MAX_VISUAL_INSPECT_FRAMES",
    "DEFAULT_MAX_VISUAL_INSPECT_RANGE_MS",
    "AgentVLMBridge",
    "HAVENToolContext",
    "HAVENToolset",
    "VLLMAgentBridge",
]
