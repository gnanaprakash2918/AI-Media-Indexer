from apps.api.routes.ingest import router as ingest_router
from apps.api.routes.media import router as media_router
from apps.api.routes.search import router as search_router

__all__ = ["ingest_router", "media_router", "search_router"]
