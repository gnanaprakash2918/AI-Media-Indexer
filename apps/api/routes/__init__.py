from apps.api.routes.agent import router as agent_router
from apps.api.routes.feedback import router as feedback_router
from apps.api.routes.ingest import router as ingest_router
from apps.api.routes.library_admin import router as library_admin_router
from apps.api.routes.media import router as media_router
from apps.api.routes.overlays import router as overlays_router
from apps.api.routes.search import router as search_router

__all__ = [
    "agent_router",
    "feedback_router",
    "ingest_router",
    "library_admin_router",
    "media_router",
    "overlays_router",
    "search_router",
]
