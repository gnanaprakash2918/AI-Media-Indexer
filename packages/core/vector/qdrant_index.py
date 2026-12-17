from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

VECTOR_NAMES = ("fused", "text", "visual", "audio")
EMBED_DIM = 768


def deterministic_point_id(video_id: UUID | str, level: str, item_id: UUID | str) -> str:
    """Return deterministic UUID5 point ID so stage retries never duplicate Qdrant points."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_id}:{level}:{item_id}"))


@dataclass(frozen=True, slots=True)
class EventVectorPoint:
    """Single point payload + sparse/dense named views for Qdrant."""

    point_id: str
    video_id: str
    event_id: str
    level: str
    start_ms: int
    end_ms: int
    best_frame_ms: int | None
    domain: str
    language: str
    manifest_hash: str
    vectors: dict[str, list[float]] = field(default_factory=dict)
    extra_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    point_id: str
    score: float
    video_id: str
    event_id: str
    level: str
    start_ms: int
    end_ms: int
    best_frame_ms: int | None
    payload: dict[str, Any]


class QdrantVectorIndex:
    """Unified Qdrant index storing full 768-d EmbeddingGemma 2 named multi-views."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "media_events",
        dim: int = EMBED_DIM,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.dim = dim
        self._client = client or AsyncQdrantClient(url=url)

    async def ensure_collection(self, *, enable_int8_quantization: bool = False) -> None:
        """Create collection with named 768-d Cosine vectors and payload indexes if missing."""
        exists = await self._client.collection_exists(self.collection_name)
        if not exists:
            vectors_config = {
                name: models.VectorParams(
                    size=self.dim,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                )
                for name in VECTOR_NAMES
            }
            quantization = (
                models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=True,
                    )
                )
                if enable_int8_quantization
                else None
            )
            await self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=vectors_config,
                quantization_config=quantization,
            )
            for field_name, schema in (
                ("video_id", models.PayloadSchemaType.KEYWORD),
                ("level", models.PayloadSchemaType.KEYWORD),
                ("domain", models.PayloadSchemaType.KEYWORD),
                ("language", models.PayloadSchemaType.KEYWORD),
                ("manifest_hash", models.PayloadSchemaType.KEYWORD),
                ("start_ms", models.PayloadSchemaType.INTEGER),
                ("end_ms", models.PayloadSchemaType.INTEGER),
            ):
                await self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                )

    async def upsert_points(self, points: Sequence[EventVectorPoint]) -> int:
        if not points:
            return 0
        q_points = [
            models.PointStruct(
                id=p.point_id,
                vector=p.vectors,
                payload={
                    "video_id": p.video_id,
                    "event_id": p.event_id,
                    "level": p.level,
                    "start_ms": p.start_ms,
                    "end_ms": p.end_ms,
                    "best_frame_ms": p.best_frame_ms,
                    "domain": p.domain,
                    "language": p.language,
                    "manifest_hash": p.manifest_hash,
                    "modalities": sorted(p.vectors.keys()),
                    **p.extra_payload,
                },
            )
            for p in points
            if p.vectors
        ]
        if not q_points:
            return 0
        await self._client.upsert(collection_name=self.collection_name, points=q_points, wait=True)
        return len(q_points)

    def _build_filter(
        self,
        *,
        video_ids: Sequence[str] | None = None,
        levels: Sequence[str] | None = None,
        domain: str | None = None,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
    ) -> models.Filter | None:
        must: list[models.Condition] = []
        if video_ids:
            must.append(models.FieldCondition(key="video_id", match=models.MatchAny(any=list(video_ids))))
        if levels:
            must.append(models.FieldCondition(key="level", match=models.MatchAny(any=list(levels))))
        if domain:
            must.append(models.FieldCondition(key="domain", match=models.MatchValue(value=domain)))
        if start_ms_gte is not None:
            must.append(models.FieldCondition(key="end_ms", range=models.Range(gte=start_ms_gte)))
        if end_ms_lte is not None:
            must.append(models.FieldCondition(key="start_ms", range=models.Range(lte=end_ms_lte)))
        return models.Filter(must=must) if must else None

    async def query_multiview_rrf(
        self,
        query_vectors: Mapping[str, list[float]],
        *,
        limit: int = 30,
        prefetch_limit: int = 60,
        video_ids: Sequence[str] | None = None,
        levels: Sequence[str] | None = None,
        domain: str | None = None,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
    ) -> list[VectorSearchHit]:
        """Single-RPC Reciprocal Rank Fusion across available 768-d named views."""
        valid = {k: v for k, v in query_vectors.items() if k in VECTOR_NAMES and v}
        if not valid:
            return []

        q_filter = self._build_filter(
            video_ids=video_ids,
            levels=levels,
            domain=domain,
            start_ms_gte=start_ms_gte,
            end_ms_lte=end_ms_lte,
        )

        if len(valid) == 1:
            view_name, vec = next(iter(valid.items()))
            res = await self._client.query_points(
                collection_name=self.collection_name,
                query=vec,
                using=view_name,
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            prefetches = [
                models.Prefetch(
                    query=vec,
                    using=view_name,
                    filter=q_filter,
                    limit=prefetch_limit,
                )
                for view_name, vec in valid.items()
            ]
            res = await self._client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )

        hits: list[VectorSearchHit] = []
        for pt in res.points:
            payload = dict(pt.payload or {})
            hits.append(
                VectorSearchHit(
                    point_id=str(pt.id),
                    score=float(pt.score),
                    video_id=str(payload.get("video_id", "")),
                    event_id=str(payload.get("event_id", "")),
                    level=str(payload.get("level", "event")),
                    start_ms=int(payload.get("start_ms", 0)),
                    end_ms=int(payload.get("end_ms", 0)),
                    best_frame_ms=payload.get("best_frame_ms"),
                    payload=payload,
                )
            )
        return hits

    async def delete_by_video(self, video_id: UUID | str) -> None:
        await self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="video_id", match=models.MatchValue(value=str(video_id)))]
                )
            ),
            wait=True,
        )

    async def close(self) -> None:
        await self._client.close()
