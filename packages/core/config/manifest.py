from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

if TYPE_CHECKING:
    from packages.core.config.settings import Settings


class ManifestMismatchError(RuntimeError):
    """Raised when the active embedding manifest does not match the stored manifest."""


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Locked embedding model names and vector dimensions."""

    vision_model: str = "google/siglip-so400m-patch14-384"
    vision_dim: int = 1152
    text_model: str = "BAAI/bge-m3"
    text_dim: int = 1024
    audio_model: str = "laion/larger_clap_music_and_speech"
    audio_dim: int = 512


def manifest_to_dict(manifest: ModelManifest) -> dict[str, Any]:
    """Serialize a ModelManifest to a JSON-compatible dictionary."""
    return asdict(manifest)


def manifest_from_dict(data: Mapping[str, Any]) -> ModelManifest:
    """Deserialize a stored Library.model_manifest dictionary into ModelManifest."""
    defaults = ModelManifest()
    return ModelManifest(
        vision_model=str(data.get("vision_model") or defaults.vision_model),
        vision_dim=int(data.get("vision_dim") or defaults.vision_dim),
        text_model=str(data.get("text_model") or defaults.text_model),
        text_dim=int(data.get("text_dim") or defaults.text_dim),
        audio_model=str(data.get("audio_model") or defaults.audio_model),
        audio_dim=int(data.get("audio_dim") or defaults.audio_dim),
    )


def manifest_from_settings(settings: Settings | None = None) -> ModelManifest:
    """Build active ModelManifest from loaded Settings/YAML profile."""
    defaults = ModelManifest()
    if settings is None:
        return defaults
    models_cfg = (settings.profile_data or {}).get("models", {}) or {}
    vis_cfg = models_cfg.get("vision_encoder", {}) or {}
    txt_cfg = models_cfg.get("text_encoder", {}) or {}
    aud_cfg = models_cfg.get("audio_encoder", {}) or {}
    return ModelManifest(
        vision_model=str(vis_cfg.get("model") or defaults.vision_model),
        vision_dim=int(vis_cfg.get("dim") or defaults.vision_dim),
        text_model=str(txt_cfg.get("model") or defaults.text_model),
        text_dim=int(txt_cfg.get("dim") or defaults.text_dim),
        audio_model=str(aud_cfg.get("model") or defaults.audio_model),
        audio_dim=int(aud_cfg.get("dim") or defaults.audio_dim),
    )


def verify_manifest(stored: ModelManifest, active: ModelManifest) -> None:
    """Verify that stored and active manifests match; raise ManifestMismatchError otherwise."""
    if stored != active:
        raise ManifestMismatchError(
            f"Model manifest mismatch: stored={stored!r}, active={active!r}. "
            "Refusing to delete or pad existing collections."
        )


async def verify_or_lock_library_manifests(
    session: AsyncSession,
    active: ModelManifest,
    *,
    lock_empty: bool = True,
) -> int:
    """Verify every library's stored model_manifest against `active`, locking empty ones."""
    from packages.core.db.models import Library

    libraries = list((await session.scalars(select(Library))).all())
    locked_count = 0
    for lib in libraries:
        stored_raw = lib.model_manifest or {}
        if not stored_raw:
            if lock_empty:
                lib.model_manifest = manifest_to_dict(active)
                locked_count += 1
            continue
        stored = manifest_from_dict(stored_raw)
        verify_manifest(stored, active)
    if locked_count > 0:
        await session.flush()
    return len(libraries)


async def verify_startup_manifest(
    session_factory: async_sessionmaker[AsyncSession],
    active: ModelManifest,
    *,
    qdrant_index: Any = None,
    lock_empty: bool = True,
) -> None:
    """Verify Postgres library manifests and optional Qdrant collection dims on startup."""
    from packages.core.db.session import session_scope

    async with session_scope(session_factory) as session:
        await verify_or_lock_library_manifests(session, active, lock_empty=lock_empty)

    if qdrant_index is not None:
        await qdrant_index.verify_manifest_lock(active)


__all__ = [
    "ManifestMismatchError",
    "ModelManifest",
    "manifest_from_dict",
    "manifest_from_settings",
    "manifest_to_dict",
    "verify_manifest",
    "verify_or_lock_library_manifests",
    "verify_startup_manifest",
]
