import asyncio

import httpx
from fastapi import FastAPI, HTTPException
from sqlalchemy import text

from indexer.db.session import engine, settings
from indexer.storage.s3 import S3

from .deps import library, router
from .routes import jobs, privacy, review, search, uploads  # noqa: F401 - register library endpoints
from .routes.session import configure_oidc


def create_app() -> FastAPI:
    app = FastAPI(title="Media Indexer", version="1.0")
    if settings.auth_mode == "oidc":
        configure_oidc(app)
    app.include_router(router)
    app.include_router(library)

    @app.middleware("http")
    async def private(request, call_next):
        response = await call_next(request)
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
                if settings.profile != "fixture":
                    raise ValueError("Unqualified manifest")
        except Exception:  # noqa: BLE001 - sanitize all dependency errors
            raise HTTPException(503, "Dependencies unavailable") from None
        return {"status": "ready", "profile": settings.profile, "channels": ["subtitle"]}

    return app


app = create_app()
