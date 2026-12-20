import asyncio
import json
import logging
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException
from sqlalchemy import text

from indexer.db.session import engine, settings
from indexer.providers.capabilities import inspect_profile
from indexer.storage.s3 import S3
from indexer.telemetry import record

from .deps import library, router
from .routes import (  # noqa: F401 - register library endpoints
    agent,
    exports,
    feedback,
    jobs,
    masks,
    privacy,
    recordings,
    review,
    saved,
    search,
    sequence,
    similar,
    stats,
    timeline,
    tracks,
    uploads,
)
from .routes.session import configure_oidc


def create_app() -> FastAPI:
    app = FastAPI(title="Media Indexer", version="1.0")
    if settings.auth_mode == "oidc":
        configure_oidc(app)
    app.include_router(router)
    app.include_router(library)

    @app.middleware("http")
    async def private(request, call_next):
        request_id = str(uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        outcome = (
            "success"
            if response.status_code < 400
            else "denied"
            if response.status_code in (401, 403, 404)
            else "failed"
        )
        logging.getLogger("indexer.api").info(
            json.dumps(record(request_id=request_id, outcome=outcome))
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/health/live")
    def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def readiness():
        try:
            async with asyncio.timeout(5):
                async with engine.connect() as db:
                    await db.execute(text("select id from libraries limit 0"))
                if settings.object_backend == "s3":
                    await asyncio.to_thread(
                        S3(settings).client.head_bucket, Bucket=settings.s3_bucket
                    )
                elif not settings.media_root.is_dir():
                    raise OSError
                async with httpx.AsyncClient(timeout=2) as client:
                    (await client.get(settings.qdrant_url + "/readyz")).raise_for_status()
                channels, unavailable = await asyncio.to_thread(
                    inspect_profile, settings.profile, settings.model_root
                )
        except Exception:  # noqa: BLE001 - sanitize all dependency errors
            raise HTTPException(503, "Dependencies unavailable") from None
        return {
            "status": "ready",
            "profile": settings.profile,
            "channels": channels,
            "unavailable": unavailable,
        }

    return app


app = create_app()
