from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

import httpx
import numpy as np
from qdrant_client import models
from sklearn.cluster import AgglomerativeClustering
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.bge_m3 import (
    BGEM3Adapter,
    BGEM3EncodedBatch,
    SparseVectorData,
)
from apps.worker.adapters.vllm import (
    DEFAULT_VLLM_ENDPOINT,
    DEFAULT_VLLM_MODEL,
    _encode_frame_data_url,
    _resolve_chat_completions_url,
    _strip_markdown_fences,
)
from apps.worker.stages._common import spans_overlap
from apps.worker.stages.s0_proxy import StageObjectStore
from packages.core.config import ModelManifest, Settings, manifest_from_settings
from packages.core.db.models import (
    Appearance,
    CanonicalEntity,
    EntityEventCaption,
    Event,
    FaceTrack,
    ModelRun,
    ObjectTrack,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    ms_range,
)
from packages.core.db.repos.timeline_repo import bulk_upsert
from packages.core.vector.qdrant_index import (
    DEFAULT_RESCORE_OVERSAMPLING,
    QdrantVectorIndex,
    deterministic_point_id,
)

logger = logging.getLogger(__name__)

DEFAULT_ENTITY_DISTANCE_THRESHOLD = 0.4
DEFAULT_ENTITY_K1 = 20
DEFAULT_ENTITY_K2 = 16


@dataclass(frozen=True, slots=True)
class LocalEntityMention:
    """Intermediate local mention E_i extracted before HAVEN global cohesion."""

    mention_idx: int
    name: str
    description: str
    entity_type: str
    event_id: UUID | None
    start_ms: int
    end_ms: int
    modality: str
    speaker_cluster_id: str | None = None
    face_cluster_id: str | None = None
    voice_cluster_id: str | None = None
    face_track_id: UUID | None = None
    object_track_id: UUID | None = None
    speaker_turn_id: UUID | None = None
    bbox: dict[str, float] | None = None
    confidence: float = 0.85


@dataclass(frozen=True, slots=True)
class Stage5Result:
    """Summary counts from Stage 5 HAVEN entity cohesion & re-captioning."""

    video_id: UUID
    local_mentions: int
    canonical_entities: int
    appearances: int
    entity_event_captions: int
    entities_global_upserted: int
    entities_events_upserted: int


class EntityTextEncoder(Protocol):
    async def encode_hybrid(self, texts: Sequence[str]) -> BGEM3EncodedBatch: ...


class EntityLLM(Protocol):
    async def canonicalize_cluster(
        self, mentions: Sequence[LocalEntityMention]
    ) -> list[dict[str, Any]]: ...

    async def recaption_entity_event(
        self,
        *,
        entity_name: str,
        entity_summary: str,
        event_caption: str,
        transcript: str,
        keyframes: Sequence[bytes] = (),
    ) -> str: ...


class _DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def groups(self) -> list[list[int]]:
        buckets: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            buckets.setdefault(self.find(i), []).append(i)
        return list(buckets.values())


class VLLMEntityLLM:
    """OpenAI-compatible vLLM helper for HAVEN entity canonicalization and Appendix A re-captioning."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_VLLM_ENDPOINT,
        model_name: str = DEFAULT_VLLM_MODEL,
        timeout_s: float = 20.0,
        client: Any = None,
    ) -> None:
        self.completions_url = _resolve_chat_completions_url(endpoint)
        self.model_name = model_name
        self.timeout_s = timeout_s
        self._client = client

    async def _post_json(self, payload: dict[str, Any]) -> str | None:
        import httpx

        if self._client is not None:
            resp = await self._client.post(self.completions_url, json=payload, timeout=self.timeout_s)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.completions_url, json=payload)
        resp.raise_for_status()
        body = resp.json()
        return str(body["choices"][0]["message"]["content"])

    async def canonicalize_cluster(
        self, mentions: Sequence[LocalEntityMention]
    ) -> list[dict[str, Any]]:
        lines = [
            f"[{m.mention_idx}] ({m.entity_type}, spk={m.speaker_cluster_id or '-'}, "
            f"face={m.face_cluster_id or '-'}) {m.name}: {m.description}"
            for m in mentions
        ]
        schema = {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "entity_type": {"type": "string"},
                            "summary": {"type": "string"},
                            "aliases": {"type": "array", "items": {"type": "string"}},
                            "mention_indices": {"type": "array", "items": {"type": "integer"}},
                        },
                        "required": ["name", "entity_type", "summary", "aliases", "mention_indices"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["entities"],
            "additionalProperties": False,
        }
        prompt = (
            "Canonicalize these coreferent video entity mentions into 1 global entity, "
            "or split into >1 entities ONLY if evidence proves distinct individuals/objects. "
            "Never split a speaker simply for changing outfits or locations.\n\n"
            + "\n".join(lines)
        )
        raw = await self._post_json(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": "Return strict JSON canonicalizing entities."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "entity_canon", "strict": True, "schema": schema},
                },
            }
        )
        if not raw:
            return []
        parsed = json.loads(_strip_markdown_fences(raw))
        return list(parsed.get("entities") or [])

    async def recaption_entity_event(
        self,
        *,
        entity_name: str,
        entity_summary: str,
        event_caption: str,
        transcript: str,
        keyframes: Sequence[bytes] = (),
    ) -> str:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Target entity: {entity_name} ({entity_summary})\n"
                    f"Scene event caption: {event_caption}\n"
                    f"Transcript: {transcript or '(none)'}\n\n"
                    "HAVEN Appendix A: Write ONE concise 1-2 sentence focused description "
                    f"describing ONLY what '{entity_name}' does, wears, holds, or says in this event. "
                    "Omit unrelated background characters or props."
                ),
            }
        ]
        for kf in list(keyframes)[:2]:
            content.append({"type": "image_url", "image_url": {"url": _encode_frame_data_url(kf)}})
        raw = await self._post_json(
            {
                "model": self.model_name,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.1,
            }
        )
        return (raw or "").strip()


def _fallback_canonicalize(mentions: Sequence[LocalEntityMention]) -> list[dict[str, Any]]:
    """Deterministic fallback canonicalization preserving speaker/face identity."""
    if not mentions:
        return []
    spk_ids = [m.speaker_cluster_id for m in mentions if m.speaker_cluster_id]
    face_ids = [m.face_cluster_id for m in mentions if m.face_cluster_id]
    # Prefer human-readable non-generic name
    names: list[str] = []
    for m in mentions:
        clean = m.name.strip()
        if clean and clean not in names:
            names.append(clean)
    primary_name = next(
        (n for n in names if not n.lower().startswith(("speaker_", "face_cluster_"))),
        names[0] if names else (spk_ids[0] if spk_ids else "Entity"),
    )
    aliases = [n for n in names if n != primary_name]
    if spk_ids and spk_ids[0] not in aliases and spk_ids[0] != primary_name:
        aliases.append(spk_ids[0])
    if face_ids and face_ids[0] not in aliases and face_ids[0] != primary_name:
        aliases.append(face_ids[0])
    type_counts: dict[str, int] = {}
    for m in mentions:
        type_counts[m.entity_type] = type_counts.get(m.entity_type, 0) + 1
    ent_type = max(type_counts.items(), key=lambda kv: kv[1])[0]
    snippets: list[str] = []
    for m in mentions:
        desc = m.description.strip()
        if desc and desc not in snippets:
            snippets.append(desc)
    return [
        {
            "name": primary_name,
            "entity_type": ent_type,
            "summary": " | ".join(snippets[:6])[:1200],
            "aliases": aliases[:12],
            "mention_indices": [m.mention_idx for m in mentions],
        }
    ]


def _fallback_focused_caption(
    *,
    entity_name: str,
    mentions_in_event: Sequence[LocalEntityMention],
    event_caption: str,
    transcript: str,
) -> str:
    parts = [f"{entity_name}:"]
    descs = [m.description.strip() for m in mentions_in_event if m.description.strip()]
    if descs:
        parts.append("; ".join(dict.fromkeys(descs)))
    elif event_caption:
        parts.append(event_caption.strip())
    if transcript:
        parts.append(f'Speech: "{transcript.strip()[:240]}"')
    return " ".join(parts).strip()


def cluster_mentions_haven(
    mentions: Sequence[LocalEntityMention],
    embeddings: np.ndarray,
    *,
    distance_threshold: float = DEFAULT_ENTITY_DISTANCE_THRESHOLD,
) -> list[list[LocalEntityMention]]:
    """Cluster local entity mentions E_i via BGE-M3 cosine agglomerative + identity force-merge."""
    n = len(mentions)
    if n == 0:
        return []
    if n == 1:
        return [[mentions[0]]]

    dsu = _DisjointSet(n)

    # 1) BGE-M3 cosine AgglomerativeClustering(distance_threshold=0.4)
    if embeddings.shape[0] == n and embeddings.shape[1] > 0:
        f32 = embeddings.astype(np.float32)
        norms = np.linalg.norm(f32, axis=1, keepdims=True)
        valid_mask = norms.squeeze(-1) > 1e-12
        # Normalize non-zero rows; replace zero vectors with orthogonal placeholders to avoid NaN cosine
        unit = np.zeros_like(f32)
        if np.any(valid_mask):
            unit[valid_mask] = f32[valid_mask] / norms[valid_mask]
        if int(np.sum(valid_mask)) >= 2:
            valid_idx = np.where(valid_mask)[0]
            clust = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=distance_threshold,
            )
            labels = clust.fit_predict(unit[valid_idx])
            by_label: dict[int, int] = {}
            for pos, lbl in enumerate(labels.tolist()):
                orig_idx = int(valid_idx[pos])
                if lbl in by_label:
                    dsu.union(by_label[lbl], orig_idx)
                else:
                    by_label[lbl] = orig_idx

    # 2) Force-merge mentions sharing speaker_cluster_id, face_cluster_id, or voice_cluster_id
    by_speaker: dict[str, int] = {}
    by_face: dict[str, int] = {}
    by_voice: dict[str, int] = {}
    by_exact_name: dict[tuple[str, str], int] = {}

    for idx, m in enumerate(mentions):
        if m.speaker_cluster_id:
            if m.speaker_cluster_id in by_speaker:
                dsu.union(by_speaker[m.speaker_cluster_id], idx)
            else:
                by_speaker[m.speaker_cluster_id] = idx
        if m.face_cluster_id:
            if m.face_cluster_id in by_face:
                dsu.union(by_face[m.face_cluster_id], idx)
            else:
                by_face[m.face_cluster_id] = idx
        if m.voice_cluster_id:
            if m.voice_cluster_id in by_voice:
                dsu.union(by_voice[m.voice_cluster_id], idx)
            else:
                by_voice[m.voice_cluster_id] = idx

        # Also merge exact normalized person/object names when no conflicting cluster ID exists
        norm_name = " ".join(m.name.strip().lower().split())
        if norm_name and not norm_name.startswith(("speaker_", "face_cluster_")):
            key = (m.entity_type, norm_name)
            if key in by_exact_name:
                prev = mentions[by_exact_name[key]]
                if not (
                    m.speaker_cluster_id
                    and prev.speaker_cluster_id
                    and m.speaker_cluster_id != prev.speaker_cluster_id
                ):
                    dsu.union(by_exact_name[key], idx)
            else:
                by_exact_name[key] = idx

    return [[mentions[i] for i in grp] for grp in dsu.groups()]


async def two_stage_entity_lookup(
    qdrant_index: QdrantVectorIndex,
    text_encoder: EntityTextEncoder,
    *,
    library_id: UUID,
    query: str,
    video_id: UUID | None = None,
    k1: int = DEFAULT_ENTITY_K1,
    k2: int = DEFAULT_ENTITY_K2,
) -> tuple[list[str], list[dict[str, Any]]]:
    """HAVEN two-stage entity retrieval: top K1=20 in entities_global -> filtered K2=16 in entities_events."""
    clean_q = query.strip()
    if not clean_q:
        return [], []
    if not await qdrant_index.client.collection_exists("entities_global"):
        return [], []

    encoded = await text_encoder.encode_hybrid([clean_q])
    if encoded.dense.shape[0] == 0:
        return [], []
    dense_q = [float(x) for x in encoded.dense[0].tolist()]
    sparse_q = encoded.sparse[0] if encoded.sparse else None

    must_global: list[models.Condition] = [
        models.FieldCondition(key="library_id", match=models.MatchValue(value=str(library_id)))
    ]
    if video_id is not None:
        must_global.append(
            models.FieldCondition(key="video_id", match=models.MatchValue(value=str(video_id)))
        )

    rescore_params = models.SearchParams(
        quantization=models.QuantizationSearchParams(
            rescore=True, oversampling=DEFAULT_RESCORE_OVERSAMPLING
        )
    )
    prefetches: list[models.Prefetch] = [
        models.Prefetch(
            query=dense_q,
            using="bge_m3",
            filter=models.Filter(must=must_global),
            limit=k1,
            params=rescore_params,
        )
    ]
    if sparse_q and sparse_q.indices:
        prefetches.append(
            models.Prefetch(
                query=models.SparseVector(indices=sparse_q.indices, values=sparse_q.values),
                using="bge_m3_sparse",
                filter=models.Filter(must=must_global),
                limit=k1,
            )
        )

    if len(prefetches) == 1:
        g_resp = await qdrant_index.client.query_points(
            collection_name="entities_global",
            query=dense_q,
            using="bge_m3",
            query_filter=models.Filter(must=must_global),
            limit=k1,
            with_payload=True,
            search_params=rescore_params,
        )
    else:
        g_resp = await qdrant_index.client.query_points(
            collection_name="entities_global",
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k1,
            with_payload=True,
        )

    matched_entity_ids: list[str] = []
    seen_ent: set[str] = set()
    for pt in g_resp.points:
        for eid in (pt.payload or {}).get("entity_ids") or []:
            s_eid = str(eid)
            if s_eid not in seen_ent:
                seen_ent.add(s_eid)
                matched_entity_ids.append(s_eid)

    if not matched_entity_ids or not await qdrant_index.client.collection_exists("entities_events"):
        return matched_entity_ids, []

    must_events: list[models.Condition] = [
        models.FieldCondition(key="library_id", match=models.MatchValue(value=str(library_id))),
        models.FieldCondition(key="entity_ids", match=models.MatchAny(any=matched_entity_ids)),
    ]
    if video_id is not None:
        must_events.append(
            models.FieldCondition(key="video_id", match=models.MatchValue(value=str(video_id)))
        )

    ev_filter = models.Filter(must=must_events)
    e_resp = await qdrant_index.client.query_points(
        collection_name="entities_events",
        query=dense_q,
        using="bge_m3",
        query_filter=ev_filter,
        limit=k2,
        with_payload=True,
        search_params=rescore_params,
    )
    hits: list[dict[str, Any]] = [
        {
            "point_id": str(pt.id),
            "score": float(pt.score),
            "payload": dict(pt.payload or {}),
        }
        for pt in e_resp.points
    ]
    return matched_entity_ids, hits


async def run_stage5_entity_cohesion(
    session: AsyncSession,
    object_store: StageObjectStore | Any,
    video_id: UUID,
    *,
    bge_adapter: EntityTextEncoder | None = None,
    llm_client: EntityLLM | None = None,
    qdrant_index: QdrantVectorIndex | None = None,
    settings: Settings | None = None,
    manifest: ModelManifest | None = None,
    distance_threshold: float = DEFAULT_ENTITY_DISTANCE_THRESHOLD,
    use_llm: bool = True,
) -> Stage5Result:
    """Execute Stage 5 HAVEN entity cohesion, canonicalization, and Appendix A re-captioning."""
    cfg = settings or Settings()
    active_manifest = manifest or manifest_from_settings(cfg)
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
    voices = list((await session.scalars(select(Voice).where(Voice.video_id == video_id))).all())
    turns = list(
        (await session.scalars(select(SpeakerTurn).where(SpeakerTurn.video_id == video_id))).all()
    )
    face_tracks = list(
        (await session.scalars(select(FaceTrack).where(FaceTrack.video_id == video_id))).all()
    )
    object_tracks = list(
        (await session.scalars(select(ObjectTrack).where(ObjectTrack.video_id == video_id))).all()
    )
    transcripts = list(
        (
            await session.scalars(
                select(TranscriptSegment).where(TranscriptSegment.video_id == video_id)
            )
        ).all()
    )

    voice_by_cluster = {v.speaker_cluster_id: v for v in voices}
    mentions: list[LocalEntityMention] = []

    # Build E_i from events, speaker_descriptions, face_tracks, and object_tracks
    for ev in events:
        s_ms = int(ev.span.lower or 0)
        e_ms = int(ev.span.upper or 0)
        cap = ev.caption_json if isinstance(ev.caption_json, dict) else {}
        spk_descs = cap.get("speaker_descriptions") or []

        # Overlapping turns and faces inside event
        ev_turns = [
            t for t in turns if spans_overlap(s_ms, e_ms, int(t.span.lower or 0), int(t.span.upper or 0))
        ]
        ev_faces = [
            f for f in face_tracks if spans_overlap(s_ms, e_ms, int(f.span.lower or 0), int(f.span.upper or 0))
        ]
        ev_objs = [
            o for o in object_tracks if spans_overlap(s_ms, e_ms, int(o.span.lower or 0), int(o.span.upper or 0))
        ]

        seen_spk_in_ev: set[str] = set()
        for sd in spk_descs:
            if not isinstance(sd, dict):
                continue
            spk_id = str(sd.get("speaker_id") or "").strip()
            if not spk_id:
                continue
            seen_spk_in_ev.add(spk_id)
            voice = voice_by_cluster.get(spk_id)
            display_name = (voice.display_name if voice and voice.display_name else None) or spk_id
            desc = " ".join(
                str(sd.get(k) or "").strip()
                for k in ("visual_traits", "actions", "description")
                if sd.get(k)
            ).strip()
            linked_turn = next((t for t in ev_turns if t.speaker_cluster_id == spk_id), None)
            linked_face = ev_faces[0] if len(ev_faces) == 1 else None
            mentions.append(
                LocalEntityMention(
                    mention_idx=len(mentions),
                    name=display_name,
                    description=desc or str(cap.get("visual_caption") or spk_id),
                    entity_type="person",
                    event_id=ev.id,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    modality="multimodal",
                    speaker_cluster_id=spk_id,
                    voice_cluster_id=spk_id,
                    face_cluster_id=linked_face.face_cluster_id if linked_face else None,
                    face_track_id=linked_face.id if linked_face else None,
                    speaker_turn_id=linked_turn.id if linked_turn else None,
                    bbox=linked_face.representative_box if linked_face else None,
                )
            )

        for turn in ev_turns:
            if turn.speaker_cluster_id in seen_spk_in_ev:
                continue
            voice = voice_by_cluster.get(turn.speaker_cluster_id)
            display_name = (voice.display_name if voice and voice.display_name else None) or turn.speaker_cluster_id
            mentions.append(
                LocalEntityMention(
                    mention_idx=len(mentions),
                    name=display_name,
                    description=str(cap.get("visual_caption") or f"Speaker {display_name}"),
                    entity_type="person",
                    event_id=ev.id,
                    start_ms=int(turn.span.lower or s_ms),
                    end_ms=int(turn.span.upper or e_ms),
                    modality="audio",
                    speaker_cluster_id=turn.speaker_cluster_id,
                    voice_cluster_id=turn.speaker_cluster_id,
                    speaker_turn_id=turn.id,
                )
            )

        for raw_ent in cap.get("entities") or []:
            ent_name = str(raw_ent).strip()
            if not ent_name:
                continue
            if any(m.event_id == ev.id and m.name.lower() == ent_name.lower() for m in mentions):
                continue
            matched_obj = next(
                (o for o in ev_objs if o.label.lower() == ent_name.lower()), None
            )
            ent_type = "person" if ent_name.lower() in {"person", "man", "woman", "speaker"} else "object"
            mentions.append(
                LocalEntityMention(
                    mention_idx=len(mentions),
                    name=ent_name,
                    description=f"{ent_name}: {cap.get('visual_caption') or ent_name}",
                    entity_type=ent_type,
                    event_id=ev.id,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    modality="vision",
                    object_track_id=matched_obj.id if matched_obj else None,
                    bbox=matched_obj.representative_box if matched_obj else None,
                )
            )

    # Also add standalone face tracks & object tracks not represented inside event captions
    represented_faces = {m.face_track_id for m in mentions if m.face_track_id is not None}
    for f in face_tracks:
        if f.id in represented_faces:
            continue
        f_s, f_e = int(f.span.lower or 0), int(f.span.upper or 0)
        ev_match = next(
            (ev for ev in events if spans_overlap(f_s, f_e, int(ev.span.lower or 0), int(ev.span.upper or 0))),
            None,
        )
        mentions.append(
            LocalEntityMention(
                mention_idx=len(mentions),
                name=f.face_cluster_id or f"face_{f.track_idx or 0}",
                description=f"Tracked face {f.face_cluster_id or f.track_idx}",
                entity_type="person",
                event_id=ev_match.id if ev_match else None,
                start_ms=f_s,
                end_ms=f_e,
                modality="face",
                face_cluster_id=f.face_cluster_id,
                face_track_id=f.id,
                bbox=f.representative_box,
            )
        )

    represented_objs = {m.object_track_id for m in mentions if m.object_track_id is not None}
    for obj in object_tracks:
        if obj.id in represented_objs:
            continue
        o_s, o_e = int(obj.span.lower or 0), int(obj.span.upper or 0)
        ev_match = next(
            (ev for ev in events if spans_overlap(o_s, o_e, int(ev.span.lower or 0), int(ev.span.upper or 0))),
            None,
        )
        mentions.append(
            LocalEntityMention(
                mention_idx=len(mentions),
                name=obj.label,
                description=f"Tracked {obj.label}",
                entity_type="person" if obj.label.lower() == "person" else "object",
                event_id=ev_match.id if ev_match else None,
                start_ms=o_s,
                end_ms=o_e,
                modality="vision",
                object_track_id=obj.id,
                bbox=obj.representative_box,
            )
        )

    # Clear existing per-video entity artifacts idempotently
    old_ent_ids = list(
        (
            await session.scalars(
                select(CanonicalEntity.entity_id).where(CanonicalEntity.video_id == video_id)
            )
        ).all()
    )
    if old_ent_ids:
        await session.execute(
            update(FaceTrack)
            .where(FaceTrack.canonical_entity_id.in_(old_ent_ids))
            .values(canonical_entity_id=None)
        )
        await session.execute(
            update(ObjectTrack)
            .where(ObjectTrack.canonical_entity_id.in_(old_ent_ids))
            .values(canonical_entity_id=None)
        )
        await session.execute(
            update(Voice)
            .where(Voice.canonical_entity_id.in_(old_ent_ids))
            .values(canonical_entity_id=None)
        )
        await session.execute(
            delete(EntityEventCaption).where(EntityEventCaption.entity_id.in_(old_ent_ids))
        )
        await session.execute(delete(Appearance).where(Appearance.entity_id.in_(old_ent_ids)))
        await session.execute(
            delete(CanonicalEntity).where(CanonicalEntity.entity_id.in_(old_ent_ids))
        )

    if not mentions:
        return Stage5Result(
            video_id=video_id,
            local_mentions=0,
            canonical_entities=0,
            appearances=0,
            entity_event_captions=0,
            entities_global_upserted=0,
            entities_events_upserted=0,
        )

    owned_bge = bge_adapter is None
    encoder = bge_adapter or BGEM3Adapter(model_name=active_manifest.text_model)
    try:
        mention_texts = [f"{m.name}: {m.description}" for m in mentions]
        encoded = await encoder.encode_hybrid(mention_texts)
        clusters = cluster_mentions_haven(
            mentions, encoded.dense, distance_threshold=distance_threshold
        )

        vlm_model = str(
            ((cfg.profile_data or {}).get("models") or {}).get("vlm") or DEFAULT_VLLM_MODEL
        )
        llm = llm_client or (
            VLLMEntityLLM(
                endpoint=str((cfg.profile_data or {}).get("vllm_endpoint") or DEFAULT_VLLM_ENDPOINT),
                model_name=vlm_model,
            )
            if use_llm
            else None
        )

        # Canonicalize/split each cluster into CanonicalEntity (E_g) + Appearances
        created_entities: list[CanonicalEntity] = []
        appearance_rows: list[dict[str, Any]] = []
        entity_events_map: dict[UUID, dict[UUID, list[LocalEntityMention]]] = {}
        face_track_links: dict[UUID, UUID] = {}
        obj_track_links: dict[UUID, UUID] = {}
        voice_links: dict[str, UUID] = {}

        mentions_by_idx = {m.mention_idx: m for m in mentions}
        for grp in clusters:
            specs: list[dict[str, Any]] = []
            if llm is not None and len(grp) > 1:
                try:
                    specs = await llm.canonicalize_cluster(grp)
                except (httpx.HTTPError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
                    logger.debug("Entity LLM canonicalization fallback: %s", exc)
                    specs = []
            if not specs:
                specs = _fallback_canonicalize(grp)

            assigned_idxs: set[int] = set()
            for spec in specs:
                raw_idxs = [
                    int(i) for i in (spec.get("mention_indices") or []) if int(i) in mentions_by_idx
                ]
                grp_idxs = [m.mention_idx for m in grp]
                chosen_idxs = [i for i in raw_idxs if i in grp_idxs] or [
                    m.mention_idx for m in grp if m.mention_idx not in assigned_idxs
                ]
                if not chosen_idxs:
                    continue
                assigned_idxs.update(chosen_idxs)
                sub_mentions = [mentions_by_idx[i] for i in chosen_idxs]

                spk_cluster = next((m.speaker_cluster_id for m in sub_mentions if m.speaker_cluster_id), None)
                face_cluster = next((m.face_cluster_id for m in sub_mentions if m.face_cluster_id), None)
                ent_id = uuid.uuid4()
                ce = CanonicalEntity(
                    entity_id=ent_id,
                    library_id=video.library_id,
                    video_id=video_id,
                    name=str(spec.get("name") or sub_mentions[0].name)[:255],
                    entity_type=str(spec.get("entity_type") or sub_mentions[0].entity_type)[:64],
                    aliases=[str(a) for a in (spec.get("aliases") or []) if str(a).strip()],
                    summary=str(spec.get("summary") or "")[:4000],
                    speaker_cluster_id=spk_cluster,
                    face_cluster_id=face_cluster,
                    metadata_json={"mention_count": len(sub_mentions)},
                )
                session.add(ce)
                created_entities.append(ce)

                if spk_cluster:
                    voice_links[spk_cluster] = ent_id

                for m in sub_mentions:
                    if m.face_track_id is not None:
                        face_track_links[m.face_track_id] = ent_id
                    if m.object_track_id is not None:
                        obj_track_links[m.object_track_id] = ent_id
                    appearance_rows.append(
                        {
                            "entity_id": ent_id,
                            "video_id": video_id,
                            "event_id": m.event_id,
                            "span": ms_range(m.start_ms, max(m.start_ms + 1, m.end_ms)),
                            "modality": m.modality,
                            "face_track_id": m.face_track_id,
                            "object_track_id": m.object_track_id,
                            "speaker_turn_id": m.speaker_turn_id,
                            "bbox": m.bbox,
                            "confidence": m.confidence,
                        }
                    )
                    if m.event_id is not None:
                        entity_events_map.setdefault(ent_id, {}).setdefault(m.event_id, []).append(m)

        await session.flush()

        for ft_id, eid in face_track_links.items():
            await session.execute(
                update(FaceTrack).where(FaceTrack.id == ft_id).values(canonical_entity_id=eid)
            )
        for ot_id, eid in obj_track_links.items():
            await session.execute(
                update(ObjectTrack).where(ObjectTrack.id == ot_id).values(canonical_entity_id=eid)
            )
        for spk_cid, eid in voice_links.items():
            await session.execute(
                update(Voice)
                .where(Voice.video_id == video_id, Voice.speaker_cluster_id == spk_cid)
                .values(canonical_entity_id=eid)
            )

        if appearance_rows:
            await bulk_upsert(session, Appearance, appearance_rows)

        # Offline entity-centric re-captioning (HAVEN Appendix A): E_e
        events_by_id = {ev.id: ev for ev in events}
        entity_by_id = {ce.entity_id: ce for ce in created_entities}
        eec_rows: list[dict[str, Any]] = []

        for ent_id, ev_dict in entity_events_map.items():
            ent = entity_by_id[ent_id]
            for ev_id, ev_mentions in ev_dict.items():
                ev_item = events_by_id.get(ev_id)
                if ev_item is None:
                    continue
                s_ms = int(ev_item.span.lower or 0)
                e_ms = int(ev_item.span.upper or 0)
                ev_transcript = " ".join(
                    tr.text.strip()
                    for tr in transcripts
                    if spans_overlap(s_ms, e_ms, int(tr.span.lower or 0), int(tr.span.upper or 0))
                )
                cap = ev_item.caption_json if isinstance(ev_item.caption_json, dict) else {}
                ev_caption = str(cap.get("visual_caption") or ev_item.combined_text or "").strip()

                focused: str = ""
                if llm is not None:
                    kf_bytes: list[bytes] = []
                    for kf_key in (ev_item.keyframe_keys or [])[:2]:
                        try:
                            kf_bytes.append(await object_store.get_object(kf_key))
                        except (FileNotFoundError, OSError) as exc:
                            logger.debug("Keyframe %s missing during recaption: %s", kf_key, exc)
                            continue
                    try:
                        focused = await llm.recaption_entity_event(
                            entity_name=ent.name,
                            entity_summary=ent.summary,
                            event_caption=ev_caption,
                            transcript=ev_transcript,
                            keyframes=kf_bytes,
                        )
                    except (httpx.HTTPError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
                        logger.debug("Entity event recaption fallback: %s", exc)
                        focused = ""
                if not focused:
                    focused = _fallback_focused_caption(
                        entity_name=ent.name,
                        mentions_in_event=ev_mentions,
                        event_caption=ev_caption,
                        transcript=ev_transcript,
                    )

                rep_box = next((m.bbox for m in ev_mentions if m.bbox), None)
                eec_rows.append(
                    {
                        "id": uuid.uuid4(),
                        "entity_id": ent_id,
                        "event_id": ev_id,
                        "video_id": video_id,
                        "focused_caption": focused,
                        "bbox": rep_box,
                        "confidence": 0.9,
                    }
                )

        if eec_rows:
            await bulk_upsert(session, EntityEventCaption, eec_rows)

        # Upsert entities_global & entities_events into Qdrant when QdrantVectorIndex provided
        eg_upserted = 0
        ee_upserted = 0
        if qdrant_index is not None and (created_entities or eec_rows):
            await qdrant_index.ensure_all_collections()
            all_texts: list[str] = []
            eg_meta: list[tuple[CanonicalEntity, int]] = []
            for ent in created_entities:
                t = f"{ent.name} {' '.join(ent.aliases or [])} {ent.summary}".strip()
                if t:
                    eg_meta.append((ent, len(all_texts)))
                    all_texts.append(t)

            ee_meta: list[tuple[dict[str, Any], int]] = []
            for row in eec_rows:
                t = str(row["focused_caption"]).strip()
                if t:
                    ee_meta.append((row, len(all_texts)))
                    all_texts.append(t)

            if all_texts:
                batch = await encoder.encode_hybrid(all_texts)

                def _sp_payload(sp: SparseVectorData) -> dict[str, Any]:
                    return {"indices": [int(i) for i in sp.indices], "values": [float(v) for v in sp.values]}

                eg_points = []
                for ent, t_idx in eg_meta:
                    vecs: dict[str, Any] = {"bge_m3": [float(x) for x in batch.dense[t_idx].tolist()]}
                    sp = batch.sparse[t_idx]
                    if sp.indices:
                        vecs["bge_m3_sparse"] = _sp_payload(sp)
                    eg_points.append(
                        {
                            "id": deterministic_point_id("canonical_entity", ent.entity_id),
                            "vector": vecs,
                            "payload": {
                                "library_id": str(video.library_id),
                                "video_id": str(video.id),
                                "level": "entity_global",
                                "entity_ids": [str(ent.entity_id)],
                                "tags": [ent.entity_type],
                            },
                        }
                    )

                ee_points = []
                for row, t_idx in ee_meta:
                    ev_row = events_by_id.get(row["event_id"])
                    if ev_row is None:
                        continue
                    vecs = {"bge_m3": [float(x) for x in batch.dense[t_idx].tolist()]}
                    sp = batch.sparse[t_idx]
                    if sp.indices:
                        vecs["bge_m3_sparse"] = _sp_payload(sp)
                    ee_points.append(
                        {
                            "id": deterministic_point_id("entity_event_caption", row["id"]),
                            "vector": vecs,
                            "payload": {
                                "library_id": str(video.library_id),
                                "video_id": str(video.id),
                                "level": "entity_event",
                                "start_ms": int(ev_row.span.lower or 0),
                                "end_ms": int(ev_row.span.upper or 0),
                                "entity_ids": [str(row["entity_id"])],
                                "tags": [],
                            },
                        }
                    )

                await qdrant_index.upsert("entities_global", eg_points)
                await qdrant_index.upsert("entities_events", ee_points)
                eg_upserted = len(eg_points)
                ee_upserted = len(ee_points)

        session.add(
            ModelRun(
                library_id=video.library_id,
                video_id=video.id,
                chunk_idx=0,
                stage="s5_cohesion",
                model_name=active_manifest.text_model,
                status="success",
                metrics={
                    "local_mentions": len(mentions),
                    "canonical_entities": len(created_entities),
                    "appearances": len(appearance_rows),
                    "entity_event_captions": len(eec_rows),
                    "entities_global_upserted": eg_upserted,
                    "entities_events_upserted": ee_upserted,
                },
            )
        )
        await session.flush()

        return Stage5Result(
            video_id=video_id,
            local_mentions=len(mentions),
            canonical_entities=len(created_entities),
            appearances=len(appearance_rows),
            entity_event_captions=len(eec_rows),
            entities_global_upserted=eg_upserted,
            entities_events_upserted=ee_upserted,
        )
    finally:
        if owned_bge and hasattr(encoder, "unload"):
            encoder.unload()


__all__ = [
    "DEFAULT_ENTITY_DISTANCE_THRESHOLD",
    "DEFAULT_ENTITY_K1",
    "DEFAULT_ENTITY_K2",
    "LocalEntityMention",
    "Stage5Result",
    "VLLMEntityLLM",
    "cluster_mentions_haven",
    "run_stage5_entity_cohesion",
    "two_stage_entity_lookup",
]
