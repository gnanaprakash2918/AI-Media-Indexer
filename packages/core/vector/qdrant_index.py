from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from qdrant_client import AsyncQdrantClient, models

from packages.core.config import ModelManifest, Settings, verify_manifest

QDRANT_POINT_NAMESPACE = uuid.UUID("7f3b9a42-5e1c-4d8a-9c6e-1b2a3c4d5e6f")

DEFAULT_QUANTIZATION_QUANTILE = 0.99
DEFAULT_RESCORE_OVERSAMPLING = 2.0
DEFAULT_UPSERT_BATCH_SIZE = 256

FILTER_PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "library_id": models.PayloadSchemaType.KEYWORD,
    "video_id": models.PayloadSchemaType.KEYWORD,
    "level": models.PayloadSchemaType.KEYWORD,
    "start_ms": models.PayloadSchemaType.INTEGER,
    "end_ms": models.PayloadSchemaType.INTEGER,
    "entity_ids": models.PayloadSchemaType.KEYWORD,
    "tags": models.PayloadSchemaType.KEYWORD,
}

ALLOWED_PAYLOAD_FIELDS: frozenset[str] = frozenset(FILTER_PAYLOAD_INDEXES.keys())


@dataclass(frozen=True, slots=True)
class CollectionSpec:
    """Declarative Qdrant collection vector schema."""

    name: str
    dense_vectors: dict[str, int]
    sparse_vectors: tuple[str, ...] = ()
    default_vector: str = ""


def build_collection_specs(
    manifest: ModelManifest | None = None,
) -> dict[str, CollectionSpec]:
    """Return the 7 canonical slim-int8 Qdrant collection definitions."""
    m = manifest or ModelManifest()
    return {
        "segments": CollectionSpec(
            name="segments",
            dense_vectors={
                "siglip": m.vision_dim,
                "bge_m3": m.text_dim,
                "clap": m.audio_dim,
            },
            sparse_vectors=("bge_m3_sparse",),
            default_vector="bge_m3",
        ),
        "entities_global": CollectionSpec(
            name="entities_global",
            dense_vectors={"bge_m3": m.text_dim},
            sparse_vectors=("bge_m3_sparse",),
            default_vector="bge_m3",
        ),
        "entities_events": CollectionSpec(
            name="entities_events",
            dense_vectors={"bge_m3": m.text_dim},
            sparse_vectors=("bge_m3_sparse",),
            default_vector="bge_m3",
        ),
        "faces": CollectionSpec(
            name="faces",
            dense_vectors={"arcface": 512},
            default_vector="arcface",
        ),
        "voices": CollectionSpec(
            name="voices",
            dense_vectors={"wespeaker": 256},
            default_vector="wespeaker",
        ),
        "objects": CollectionSpec(
            name="objects",
            dense_vectors={"siglip": m.vision_dim},
            default_vector="siglip",
        ),
        "reid": CollectionSpec(
            name="reid",
            dense_vectors={"reid": 512},
            default_vector="reid",
        ),
    }


COLLECTION_SPECS: dict[str, CollectionSpec] = build_collection_specs()


def deterministic_point_id(kind: str, primary_key: uuid.UUID | str) -> str:
    """Derive a deterministic UUID string from an entity kind and Postgres primary key."""
    return str(uuid.uuid5(QDRANT_POINT_NAMESPACE, f"{kind}:{primary_key}"))


def sanitize_filter_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only filter-only payload fields so full text blobs stay in Postgres."""
    if not payload:
        return {}
    return {k: v for k, v in payload.items() if k in ALLOWED_PAYLOAD_FIELDS and v is not None}


def _build_quantization_config() -> models.ScalarQuantization:
    return models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8,
            quantile=DEFAULT_QUANTIZATION_QUANTILE,
            always_ram=True,
        )
    )


def _normalize_vector_input(
    raw_vector: Any,
    default_vector_name: str,
) -> models.VectorStruct:
    if isinstance(raw_vector, Mapping):
        normalized: dict[str, models.Vector] = {}
        for name, val in raw_vector.items():
            if isinstance(val, models.SparseVector):
                normalized[name] = val
            elif isinstance(val, Mapping) and "indices" in val and "values" in val:
                normalized[name] = models.SparseVector(
                    indices=[int(i) for i in val["indices"]],
                    values=[float(v) for v in val["values"]],
                )
            elif hasattr(val, "indices") and hasattr(val, "values"):
                normalized[name] = models.SparseVector(
                    indices=[int(i) for i in val.indices],
                    values=[float(v) for v in val.values],
                )
            else:
                normalized[name] = [float(x) for x in val]
        return normalized
    if default_vector_name:
        return {default_vector_name: [float(x) for x in raw_vector]}
    return [float(x) for x in raw_vector]


def _iter_batches[T](items: Sequence[T], batch_size: int) -> Iterable[Sequence[T]]:
    step = max(1, batch_size)
    for start in range(0, len(items), step):
        yield items[start : start + step]


class QdrantVectorIndex:
    """Async Qdrant schema, alias, and slim int8 vector index manager."""

    def __init__(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        client: AsyncQdrantClient | None = None,
        manifest: ModelManifest | None = None,
        timeout: int = 30,
    ) -> None:
        self.url = url or Settings().qdrant_url
        self.manifest = manifest or ModelManifest()
        self.specs = build_collection_specs(self.manifest)
        self._client = client or AsyncQdrantClient(
            url=self.url,
            api_key=api_key,
            timeout=timeout,
            check_compatibility=False,
        )
        self._owns_client = client is None

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    def build_vectors_config(
        self, spec: CollectionSpec
    ) -> dict[str, models.VectorParams]:
        """Build on-disk full-precision + int8 always-RAM VectorParams for a collection."""
        return {
            vec_name: models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
                on_disk=True,
                quantization_config=_build_quantization_config(),
            )
            for vec_name, dim in spec.dense_vectors.items()
        }

    def build_sparse_vectors_config(
        self, spec: CollectionSpec
    ) -> dict[str, models.SparseVectorParams] | None:
        """Build sparse vector index params when the collection has sparse vectors."""
        if not spec.sparse_vectors:
            return None
        return {
            sparse_name: models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True)
            )
            for sparse_name in spec.sparse_vectors
        }

    async def ensure_collection(
        self,
        spec: CollectionSpec,
        *,
        physical_name: str | None = None,
        alias_name: str | None = None,
    ) -> str:
        """Create a collection (if absent) with int8 quantization, on_disk fp32, and filter indexes."""
        target_name = physical_name or spec.name
        exists = await self._client.collection_exists(target_name)
        if not exists:
            sparse_cfg = self.build_sparse_vectors_config(spec)
            await self._client.create_collection(
                collection_name=target_name,
                vectors_config=self.build_vectors_config(spec),
                sparse_vectors_config=sparse_cfg,
                quantization_config=_build_quantization_config(),
                on_disk_payload=True,
            )

        info = await self._client.get_collection(target_name)
        existing_schema = info.payload_schema or {}
        for field_name, field_type in FILTER_PAYLOAD_INDEXES.items():
            if field_name not in existing_schema:
                await self._client.create_payload_index(
                    collection_name=target_name,
                    field_name=field_name,
                    field_schema=field_type,
                    wait=True,
                )

        if alias_name and alias_name != target_name:
            await self.ensure_alias(target_name, alias_name)
        return target_name

    async def ensure_all_collections(self) -> list[str]:
        """Create all 7 canonical collections and their filter-only payload indexes."""
        created_or_verified: list[str] = []
        for spec in self.specs.values():
            name = await self.ensure_collection(spec)
            created_or_verified.append(name)
        return created_or_verified

    async def ensure_alias(self, collection_name: str, alias: str) -> None:
        """Point `alias` at `collection_name` if not already pointing there."""
        aliases_resp = await self._client.get_aliases()
        existing_target: str | None = None
        for desc in aliases_resp.aliases:
            if desc.alias_name == alias:
                existing_target = desc.collection_name
                break
        if existing_target == collection_name:
            return
        if existing_target is not None:
            await self.swap_alias(existing_target, collection_name, alias)
            return
        await self._client.update_collection_aliases(
            change_aliases_operations=[
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=collection_name,
                        alias_name=alias,
                    )
                )
            ]
        )

    async def swap_alias(self, old_col: str, new_col: str, alias: str) -> None:
        """Atomically swap `alias` from `old_col` to `new_col` for zero-downtime upgrades."""
        if not await self._client.collection_exists(new_col):
            raise LookupError(f"Target Qdrant collection {new_col!r} does not exist")

        aliases_resp = await self._client.get_aliases()
        current_target: str | None = None
        for desc in aliases_resp.aliases:
            if desc.alias_name == alias:
                current_target = desc.collection_name
                break

        ops: list[models.AliasOperations] = []
        if current_target is not None:
            if old_col and current_target != old_col:
                raise ValueError(
                    f"Alias {alias!r} points to {current_target!r}, expected {old_col!r}"
                )
            ops.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias)
                )
            )
        ops.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=new_col,
                    alias_name=alias,
                )
            )
        )
        await self._client.update_collection_aliases(change_aliases_operations=ops)

    async def verify_manifest_lock(
        self, active_manifest: ModelManifest | None = None
    ) -> None:
        """Refuse to proceed if existing Qdrant collection dimensions contradict active_manifest."""
        active = active_manifest or self.manifest
        expected_specs = build_collection_specs(active)

        for col_name, expected in expected_specs.items():
            if not await self._client.collection_exists(col_name):
                continue
            info = await self._client.get_collection(col_name)
            vectors_cfg = info.config.params.vectors
            if not isinstance(vectors_cfg, Mapping):
                continue

            stored_siglip = vectors_cfg.get("siglip")
            stored_bge = vectors_cfg.get("bge_m3")
            stored_clap = vectors_cfg.get("clap")

            stored_manifest = ModelManifest(
                vision_model=active.vision_model,
                vision_dim=(
                    int(stored_siglip.size)
                    if stored_siglip is not None
                    else active.vision_dim
                ),
                text_model=active.text_model,
                text_dim=(
                    int(stored_bge.size)
                    if stored_bge is not None
                    else active.text_dim
                ),
                audio_model=active.audio_model,
                audio_dim=(
                    int(stored_clap.size)
                    if stored_clap is not None
                    else active.audio_dim
                ),
            )
            verify_manifest(stored_manifest, active)

            for vec_name, expected_dim in expected.dense_vectors.items():
                actual = vectors_cfg.get(vec_name)
                if actual is not None and int(actual.size) != expected_dim:
                    raise ValueError(
                        f"Qdrant collection {col_name!r} vector {vec_name!r} dim "
                        f"{actual.size} != expected {expected_dim}"
                    )

    async def upsert(
        self,
        collection: str,
        points: list[dict[str, Any]],
        *,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
        strict_payload: bool = True,
    ) -> None:
        """Batch-upsert points into `collection` using deterministic UUIDs and filter payloads."""
        if not points:
            return
        spec = self.specs.get(collection)
        default_vec = spec.default_vector if spec is not None else ""

        structs: list[models.PointStruct] = []
        for raw in points:
            pid = str(raw["id"])
            vec = _normalize_vector_input(raw["vector"], default_vec)
            raw_payload = raw.get("payload")
            payload = (
                sanitize_filter_payload(raw_payload)
                if strict_payload
                else dict(raw_payload or {})
            )
            structs.append(models.PointStruct(id=pid, vector=vec, payload=payload))

        for batch in _iter_batches(structs, batch_size):
            await self._client.upsert(
                collection_name=collection,
                points=list(batch),
                wait=True,
            )

    async def search(
        self,
        collection: str,
        vector: list[float],
        limit: int = 10,
        *,
        using: str | None = None,
        query_filter: models.Filter | None = None,
        rescore: bool = True,
        oversampling: float = DEFAULT_RESCORE_OVERSAMPLING,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        """Query dense vectors with explicit int8 quantization rescoring (`rescore=True`)."""
        spec = self.specs.get(collection)
        vector_name = using or (spec.default_vector if spec is not None else None)
        search_params = models.SearchParams(
            quantization=models.QuantizationSearchParams(
                rescore=rescore,
                oversampling=oversampling,
            )
        )
        response = await self._client.query_points(
            collection_name=collection,
            query=[float(x) for x in vector],
            using=vector_name or None,
            query_filter=query_filter,
            limit=limit,
            with_payload=with_payload,
            search_params=search_params,
        )
        return [
            {
                "id": str(pt.id),
                "score": float(pt.score),
                "payload": dict(pt.payload or {}),
            }
            for pt in response.points
        ]

    async def search_sparse(
        self,
        collection: str,
        indices: Sequence[int],
        values: Sequence[float],
        limit: int = 10,
        *,
        using: str = "bge_m3_sparse",
        query_filter: models.Filter | None = None,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        """Query sparse lexical weights in `collection`."""
        response = await self._client.query_points(
            collection_name=collection,
            query=models.SparseVector(
                indices=[int(i) for i in indices],
                values=[float(v) for v in values],
            ),
            using=using,
            query_filter=query_filter,
            limit=limit,
            with_payload=with_payload,
        )
        return [
            {
                "id": str(pt.id),
                "score": float(pt.score),
                "payload": dict(pt.payload or {}),
            }
            for pt in response.points
        ]


__all__ = [
    "ALLOWED_PAYLOAD_FIELDS",
    "COLLECTION_SPECS",
    "DEFAULT_QUANTIZATION_QUANTILE",
    "DEFAULT_RESCORE_OVERSAMPLING",
    "DEFAULT_UPSERT_BATCH_SIZE",
    "FILTER_PAYLOAD_INDEXES",
    "QDRANT_POINT_NAMESPACE",
    "CollectionSpec",
    "QdrantVectorIndex",
    "build_collection_specs",
    "deterministic_point_id",
    "sanitize_filter_payload",
]
