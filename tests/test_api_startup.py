"""Baseline test: API startup and route registration."""

from __future__ import annotations

import importlib
import pytest


ROUTE_MODULES = [
    "api.routes.agent",
    "api.routes.events",
    "api.routes.faces",
    "api.routes.identities",
    "api.routes.ingest",
    "api.routes.library",
    "api.routes.media",
    "api.routes.overlays",
    "api.routes.search",
    "api.routes.system",
    "api.routes.voices",
]


@pytest.mark.parametrize("module_name", ROUTE_MODULES)
def test_route_module_imports(module_name: str) -> None:
    """Every API route module must import without ImportError."""
    mod = importlib.import_module(module_name)
    assert hasattr(mod, "router")


def test_create_app() -> None:
    """create_app() must succeed without loading heavy ML models."""
    from api.server import create_app

    app = create_app()
    assert app is not None
    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/health" in paths or "/system/health" in paths or len(paths) > 5


def test_wiring_fixes_prework() -> None:
    """Verify the PW-2 wiring fixes are in place."""
    import inspect
    from config import settings
    from core.processing.identity import FaceManager
    from core.processing.identity.face_detector import FaceDetector
    from core.ingestion.stages.frame_stage import FrameStage

    # 1. ast_model_id exists in settings
    assert hasattr(settings, "ast_model_id")
    assert settings.ast_model_id == "MIT/ast-finetuned-audioset-10-10-0.4593"

    # 2. vllm_base_url does not collide with API port 8000
    assert settings.vllm_base_url != "http://localhost:8000"

    # 3. FaceDetector._load_image takes self
    sig = inspect.signature(FaceDetector._load_image)
    assert list(sig.parameters.keys())[0] == "self"

    # 4. FaceManager.match_or_create_cluster accepts (embedding, existing_clusters, threshold)
    fm_sig = inspect.signature(FaceManager.match_or_create_cluster)
    assert list(fm_sig.parameters.keys()) == [
        "self",
        "embedding",
        "existing_clusters",
        "threshold",
    ]

    # 5. FrameStage.__init__ accepts ocr_engine
    fs_sig = inspect.signature(FrameStage.__init__)
    assert "ocr_engine" in fs_sig.parameters
