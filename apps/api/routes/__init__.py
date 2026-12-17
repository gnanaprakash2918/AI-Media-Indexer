from apps.api.routes.cctv import router as cctv_router
from apps.api.routes.entities import router as entities_router
from apps.api.routes.graph import router as graph_router
from apps.api.routes.ingest import router as ingest_router
from apps.api.routes.media import router as media_router
from apps.api.routes.search import router as search_router

__all__ = [
    "cctv_router",
    "entities_router",
    "graph_router",
    "ingest_router",
    "media_router",
    "search_router",
]
