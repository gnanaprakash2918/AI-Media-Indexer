from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env and the selected YAML profile."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    profile_path: Path = Field(default=Path("profiles/laptop-8gb.yaml"))
    postgres_dsn: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/ai_media"
    )
    qdrant_url: str = Field(default="http://localhost:6333")
    minio_endpoint: str = Field(default="http://localhost:9000")
    minio_access_key: str = Field(default="minioadmin")
    minio_secret_key: str = Field(default="minioadmin")
    minio_bucket: str = Field(default="media-assets")
    storage_backend: str = Field(default="s3")
    local_storage_path: Path = Field(default=Path(".data/object_store"))
    s3_region: str = Field(default="us-east-1")
    encoder_service_url: str | None = Field(default=None)

    auth_enabled: bool = Field(default=False)
    jwt_secret: str = Field(default="dev-insecure-jwt-secret-change-in-production")
    jwt_issuer: str = Field(default="ai-media-indexer")
    otel_service_name: str = Field(default="ai-media-indexer")
    otel_exporter_endpoint: str | None = Field(default=None)

    profile_data: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, context: Any, /) -> None:
        if not self.profile_data and self.profile_path.exists():
            with self.profile_path.open("r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            object.__setattr__(self, "profile_data", loaded)
        if not self.encoder_service_url:
            enc_cfg = ((self.profile_data or {}).get("models") or {}).get("encoder_service") or {}
            if isinstance(enc_cfg, dict) and enc_cfg.get("url"):
                object.__setattr__(self, "encoder_service_url", str(enc_cfg["url"]))
