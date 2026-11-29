from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from apps.api.routes.ingest import router as ingest_router
from packages.core.config import (
    ManifestMismatchError,
    Settings,
    manifest_from_settings,
    verify_startup_manifest,
)
from packages.core.db.session import create_engine, create_session_factory

logger = logging.getLogger(__name__)


class MediaIndexerApp(FastAPI):
    """FastAPI app preserving dict-like metadata access for startup checks."""

    def __getitem__(self, key: str) -> Any:
        if key == "name":
            return self.title
        if key == "settings":
            return self.state.settings
        if key == "manifest":
            return self.state.manifest
        raise KeyError(key)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> Any:
    settings: Settings = app.state.settings
    manifest = app.state.manifest
    verify_on_startup = bool(getattr(app.state, "verify_manifest_on_startup", True))

    if verify_on_startup:
        session_factory = getattr(app.state, "session_factory", None)
        qdrant_index = getattr(app.state, "qdrant_index", None)
        temp_engine = None
        try:
            if session_factory is None:
                temp_engine = create_engine(settings.postgres_dsn)
                session_factory = create_session_factory(temp_engine)
            await verify_startup_manifest(
                session_factory,
                manifest,
                qdrant_index=qdrant_index,
                lock_empty=True,
            )
        except ManifestMismatchError:
            raise
        except OSError as exc:
            if getattr(app.state, "require_manifest_check_on_startup", False):
                raise
            logger.warning("Skipping DB manifest check on startup (DB unreachable): %s", exc)
        finally:
            if temp_engine is not None:
                await temp_engine.dispose()

    try:
        yield
    finally:
        engine = getattr(app.state, "engine", None)
        if engine is not None:
            await engine.dispose()


def create_app(settings: Settings | None = None) -> MediaIndexerApp:
    """Create and configure the FastAPI application (zero ML imports)."""
    cfg = settings or Settings()
    application = MediaIndexerApp(
        title="ai-media-indexer-api",
        version="0.1.0",
        lifespan=_lifespan,
    )
    application.state.settings = cfg
    application.state.manifest = manifest_from_settings(cfg)
    application.state.verify_manifest_on_startup = True
    application.include_router(ingest_router)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
