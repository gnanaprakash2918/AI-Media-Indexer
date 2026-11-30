from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from apps.api.retrieval.reranker import BGERerankerAdapter
from apps.api.routes.agent import router as agent_router
from apps.api.routes.feedback import router as feedback_router
from apps.api.routes.ingest import router as ingest_router
from apps.api.routes.library_admin import router as library_admin_router
from apps.api.routes.media import router as media_router
from apps.api.routes.overlays import router as overlays_router
from apps.api.routes.search import router as search_router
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

    # Optionally preload BGE-Reranker-v2-m3 once at API startup
    load_reranker = bool(
        getattr(
            app.state,
            "load_reranker_on_startup",
            os.environ.get("LOAD_RERANKER_ON_STARTUP", "0") == "1",
        )
    )
    if load_reranker:
        reranker = getattr(app.state, "reranker", None)
        if reranker is None:
            reranker_cfg = (settings.profile_data or {}).get("models", {}).get("reranker", {}) or {}
            reranker = BGERerankerAdapter(
                model_name=str(reranker_cfg.get("model") or "BAAI/bge-reranker-v2-m3"),
                precision=str(reranker_cfg.get("precision") or "fp16"),
            )
            app.state.reranker = reranker
        if hasattr(reranker, "load"):
            await asyncio.to_thread(reranker.load)

    try:
        yield
    finally:
        for attr in ("qdrant_index", "query_planner", "vlm_verifier"):
            resource = getattr(app.state, attr, None)
            if resource is not None and hasattr(resource, "aclose"):
                await resource.aclose()
        reranker = getattr(app.state, "reranker", None)
        if reranker is not None and hasattr(reranker, "unload"):
            reranker.unload()
        engine = getattr(app.state, "engine", None)
        if engine is not None:
            await engine.dispose()


def create_app(settings: Settings | None = None) -> MediaIndexerApp:
    """Create and configure the FastAPI application (zero ML imports at import time)."""
    cfg = settings or Settings()
    application = MediaIndexerApp(
        title="ai-media-indexer-api",
        version="0.1.0",
        lifespan=_lifespan,
    )
    application.state.settings = cfg
    application.state.manifest = manifest_from_settings(cfg)
    application.state.verify_manifest_on_startup = True
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(ingest_router)
    application.include_router(search_router)
    application.include_router(media_router)
    application.include_router(overlays_router)
    application.include_router(feedback_router)
    application.include_router(agent_router)
    application.include_router(library_admin_router)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    web_dist = Path(__file__).resolve().parents[1] / "web" / "dist"
    web_index = web_dist / "index.html"
    if web_index.is_file():
        assets_dir = web_dist / "assets"
        if assets_dir.is_dir():
            application.mount("/assets", StaticFiles(directory=assets_dir), name="web-assets")

        @application.get("/", include_in_schema=False)
        async def serve_web_index() -> FileResponse:
            return FileResponse(web_index, media_type="text/html")

    return application


app = create_app()
