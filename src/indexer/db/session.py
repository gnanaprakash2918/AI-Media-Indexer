from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from indexer.telemetry.database import instrument


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "postgresql+asyncpg://indexer@127.0.0.1/indexer"
    object_backend: Literal["local", "s3"] = "local"
    media_root: Path = Path(".local/objects")
    model_root: Path = Path(".local/models")
    s3_endpoint: str = "http://127.0.0.1:9000"
    s3_bucket: str = "indexer-development"
    s3_access_key: str = Field(default="", repr=False)
    s3_secret_key: str = Field(default="", repr=False)
    qdrant_url: str = "http://127.0.0.1:6333"
    profile: Literal["fixture", "base", "plus", "live"] = "fixture"
    auth_mode: Literal["local", "fixture", "oidc"] = "local"
    local_retrieval: bool = False
    clip_model: Literal["off", "gemma", "qwen"] = "off"
    multimodal_rerank: bool = True
    hybrid_retrieval: bool = True
    visual_review_budget: int = Field(default=3, ge=1, le=9)
    face_grouping: Literal["main", "hybrid", "query-decompose"] = "hybrid"
    voice_grouping: Literal["auto", "main", "wespeaker", "eres2net", "hybrid"] = "auto"
    indexer_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    indexer_log_format: Literal["auto", "console", "json"] = "auto"
    indexer_log_color: Literal["auto", "always", "never"] = "auto"
    indexer_log_dir: Path | None = None
    max_inflight_bytes: int = Field(default=268435456, gt=0)

    @field_validator("indexer_log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value):
        return value.strip().upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_auth(self) -> Self:
        if "local_retrieval" not in self.model_fields_set:
            self.local_retrieval = self.profile == "fixture" and self.auth_mode == "local"
        if self.profile != "fixture" and self.auth_mode != "oidc":
            raise ValueError("Deployment requires OIDC")
        return self


settings = Settings()
# Short-lived tools, background jobs and callers without ASGI lifespan can
# run on different event loops. Never share asyncpg connections across them.
engine = create_async_engine(settings.database_url, poolclass=NullPool, hide_parameters=True)
instrument(engine)


def service_engine(*, pool_size: int, max_overflow: int = 0):
    """Own a bounded pool for one serving event loop, created on first use."""
    database = create_async_engine(
        settings.database_url,
        hide_parameters=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
    )
    instrument(database)
    return database
