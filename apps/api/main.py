from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from apps.api.routes.ingest import router as ingest_router
from packages.core.config import ModelManifest, Settings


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
    application.state.manifest = ModelManifest()
    application.include_router(ingest_router)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
