import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text

from indexer.db.session import service_engine, settings
from indexer.providers import clips, local
from indexer.providers.capabilities import inspect_profile
from indexer.storage.s3 import S3
from indexer.telemetry import configured, emit
from indexer.telemetry.http import RequestLog

from .deps import library, request_engine, router
from .routes import (  # noqa: F401 - register library endpoints
    agent,
    clip_search,
    councils,
    evaluations,
    exports,
    feedback,
    hierarchy,
    insights,
    jobs,
    links,
    masks,
    metrics,
    models,
    name_matches,
    privacy,
    recordings,
    regions,
    review,
    saved,
    search,
    sequence,
    similar,
    sprites,
    stats,
    timeline,
    tracks,
    transports,
    uploads,
)
from .routes.search_contracts import register_events
from .routes.session import configure_oidc

library.include_router(councils.router)


@asynccontextmanager
async def lifespan(app):
    with configured("api", settings):
        async with AsyncExitStack() as cleanup:
            database = service_engine(pool_size=5, max_overflow=10)
            cleanup.push_async_callback(database.dispose)
            cleanup.push_async_callback(local.shutdown)
            cleanup.push_async_callback(clips.moments.shutdown)
            cleanup.callback(emit, "service.stopping")
            emit("service.ready", profile=settings.profile, backend=settings.object_backend)
            yield {"database": database}


def create_app() -> FastAPI:
    app = FastAPI(title="Media Indexer", version="1.0", lifespan=lifespan)
    if settings.auth_mode == "oidc":
        configure_oidc(app)
    app.include_router(router)
    app.include_router(library)

    app.add_middleware(RequestLog)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Validation inputs, messages and even dictionary keys may contain private text.
        return JSONResponse(
            status_code=422,
            content={
                "detail": [{"loc": ["request"], "msg": "Invalid request", "type": "value_error"}]
            },
        )

    @app.get("/health/live")
    def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def readiness(request: Request):
        dependency = "database"
        try:
            async with asyncio.timeout(5):
                async with request_engine(request).connect() as db:
                    await db.execute(text("select id from libraries limit 0"))
                emit("dependency.check", logging.DEBUG, dependency=dependency)
                dependency = "storage"
                if settings.object_backend == "s3":
                    await asyncio.to_thread(
                        S3(settings).client.head_bucket, Bucket=settings.s3_bucket
                    )
                elif not settings.media_root.is_dir():
                    raise OSError
                emit("dependency.check", logging.DEBUG, dependency=dependency)
                dependency = "vectors"
                async with httpx.AsyncClient(timeout=2) as client:
                    (await client.get(settings.qdrant_url + "/readyz")).raise_for_status()
                emit("dependency.check", logging.DEBUG, dependency=dependency)
                dependency = "providers"
                channels, unavailable = await asyncio.to_thread(
                    inspect_profile, settings.profile, settings.model_root
                )
                emit("dependency.check", logging.DEBUG, dependency=dependency)
        except Exception as exc:  # noqa: BLE001 - sanitize errors at the service boundary
            emit("dependency.failed", logging.ERROR, dependency=dependency, error=exc)
            raise HTTPException(503, "Dependencies unavailable") from None
        return {
            "status": "ready",
            "profile": settings.profile,
            "channels": channels,
            "unavailable": unavailable,
        }

    register_events(app.openapi())
    return app


app = create_app()
