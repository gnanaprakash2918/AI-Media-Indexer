from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, Field

from packages.core.config.settings import Settings


class ModelManifest(BaseModel):
    """Immutable versioned model-space contract to prevent silent vector mixing."""

    model_config = {"frozen": True}

    embedding_model: str = "google/embeddinggemma-2"
    embedding_dim: int = Field(default=768, ge=128, le=768)
    embedding_dtype: str = "bfloat16"
    vlm_model: str = "google/gemma-4-12b"
    asr_model: str = "large-v3-turbo"
    indic_router_enabled: bool = True

    @classmethod
    def from_settings(cls, settings: Settings) -> ModelManifest:
        return cls(
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            embedding_dtype=settings.embedding_dtype,
            vlm_model=settings.vllm_model,
            asr_model=settings.asr_model,
            indic_router_enabled=settings.enable_tamil_indic_router,
        )

    def manifest_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of this manifest."""
        payload = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
