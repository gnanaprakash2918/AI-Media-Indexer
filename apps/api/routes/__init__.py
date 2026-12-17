from apps.api.routes.a2a import router as a2a_router
from apps.api.routes.agent import router as agent_router
from apps.api.routes.cctv import router as cctv_router
from apps.api.routes.entities import router as entities_router
from apps.api.routes.graph import router as graph_router
from apps.api.routes.ingest import router as ingest_router
from apps.api.routes.media import router as media_router
from apps.api.routes.review import router as review_router
from apps.api.routes.search import router as search_router
from apps.api.routes.system import router as system_router

__all__ = [
    "a2a_router",
    "agent_router",
    "cctv_router",
    "entities_router",
    "graph_router",
    "ingest_router",
    "media_router",
    "review_router",
    "search_router",
    "system_router",
]
