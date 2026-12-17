from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.mcp_server import router as mcp_router
from apps.api.routes import (
    a2a_router,
    agent_router,
    cctv_router,
    entities_router,
    graph_router,
    ingest_router,
    media_router,
    review_router,
    search_router,
    system_router,
)
from packages.core.config import Settings, get_settings
from packages.core.db import create_engine, create_session_factory
from packages.core.storage import LocalObjectStore, ObjectStore


def create_app(
    *,
    settings: Settings | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    object_store: ObjectStore | None = None,
) -> FastAPI:
    """Create zero-auth FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        engine = None
        if getattr(app.state, "session_factory", None) is None:
            engine = create_engine(cfg.postgres_dsn)
            app.state.session_factory = create_session_factory(engine)
        if getattr(app.state, "object_store", None) is None:
            app.state.object_store = LocalObjectStore(cfg.object_store_path)
        try:
            yield
        finally:
            if engine is not None:
                await engine.dispose()

    app = FastAPI(title="AI-Media-Indexer", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    if session_factory is not None:
        app.state.session_factory = session_factory
    if object_store is not None:
        app.state.object_store = object_store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "profile": cfg.ami_profile}

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        db_ok = False
        qdrant_ok = False
        try:
            async with app.state.session_factory() as session:
                await session.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{cfg.qdrant_url.rstrip('/')}/collections")
                qdrant_ok = r.status_code == 200
        except Exception:
            qdrant_ok = False

        return {
            "ready": db_ok and qdrant_ok,
            "postgres": db_ok,
            "qdrant": qdrant_ok,
            "vllm_base_url": cfg.vllm_base_url,
            "vllm_model": cfg.vllm_model,
        }

    app.include_router(ingest_router)
    app.include_router(media_router)
    app.include_router(search_router)
    app.include_router(entities_router)
    app.include_router(graph_router)
    app.include_router(cctv_router)
    app.include_router(agent_router)
    app.include_router(system_router)
    app.include_router(review_router)
    app.include_router(a2a_router)
    app.include_router(mcp_router)

    from pathlib import Path

    from fastapi.staticfiles import StaticFiles

    dist_dir = Path("apps/web/dist")
    if dist_dir.exists() and dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="web")

    return app


app = create_app()
