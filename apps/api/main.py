from __future__ import annotations

from packages.core.config import ModelManifest, Settings


def create_app() -> dict[str, object]:
    """Minimal API application factory for startup and smoke testing."""
    return {
        "name": "ai-media-indexer-api",
        "settings": Settings(),
        "manifest": ModelManifest(),
    }


app = create_app()
