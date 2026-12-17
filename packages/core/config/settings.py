from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Hardware-agnostic application settings loaded from .env and profile YAML."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ami_profile: str = "max-accuracy"
    profiles_dir: Path = Path("profiles")

    # PostgreSQL
    postgres_dsn: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_media"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "media_events"

    # Object Storage
    object_store_backend: Literal["local", "s3"] = "local"
    object_store_path: Path = Path("data/objects")
    s3_endpoint_url: str | None = None
    s3_bucket: str = "media-assets"
    s3_access_key: str | None = None
    s3_secret_key: str | None = None

    # Swappable vLLM / OpenAI-compatible VLM & LLM (Gemma 4 default)
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_model: str = "google/gemma-4-12b"
    vllm_api_key: str = ""

    # Unified Multimodal Embeddings (always bf16 or fp32, never fp16)
    embedding_model: str = "google/embeddinggemma-2"
    embedding_dim: int = Field(default=768, ge=128, le=768)
    embedding_dtype: Literal["bfloat16", "float32"] = "bfloat16"

    # ASR & Perception
    asr_model: str = "large-v3-turbo"
    enable_tamil_indic_router: bool = True
    enable_entity_tracking: bool = True
    enable_diarization: bool = True
    enable_ocr: bool = True

    # Optional External Enrichment
    tmdb_api_key: str = ""
    omdb_api_key: str = ""
    brave_api_key: str = ""

    @field_validator("embedding_dtype", mode="before")
    @classmethod
    def _reject_fp16(cls, value: str) -> str:
        normalized = str(value).strip().lower()
        if normalized in {"fp16", "float16", "half"}:
            raise ValueError(
                "EmbeddingGemma 2 must run in bfloat16 or float32 (fp16 causes NaNs/degradation)."
            )
        if normalized == "bf16":
            return "bfloat16"
        if normalized == "fp32":
            return "float32"
        return normalized

    def load_profile(self) -> dict[str, Any]:
        """Load the active profile YAML if present."""
        profile_path = self.profiles_dir / f"{self.ami_profile}.yaml"
        if not profile_path.exists():
            return {}
        data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
