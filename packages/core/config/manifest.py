from __future__ import annotations

from dataclasses import dataclass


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


def verify_manifest(stored: ModelManifest, active: ModelManifest) -> None:
    """Verify that stored and active manifests match; raise ManifestMismatchError otherwise."""
    if stored != active:
        raise ManifestMismatchError(
            f"Model manifest mismatch: stored={stored!r}, active={active!r}. "
            "Refusing to delete or pad existing collections."
        )
