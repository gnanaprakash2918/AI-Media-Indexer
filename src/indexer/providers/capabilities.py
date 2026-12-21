"""Only report channels backed by an installed, compatible processor."""

from pathlib import Path

import yaml

from .registry import Manifest

BUILTIN = {"text_index": None, "subtitles": "subtitle"}


def capabilities(config: dict, root: Path, installed: dict[str, Manifest]):
    enabled: list[str] = []
    unavailable: list[str] = []
    required = config["required_if_present"]
    for channel in [*required, *config["optional"]]:
        if channel in BUILTIN:
            if name := BUILTIN[channel]:
                enabled.append(name)
            continue
        try:
            manifest = Manifest.model_validate_json((root / f"{channel}.json").read_bytes())
            if installed.get(channel) != manifest or manifest.remote_allowed:
                raise ValueError("Incompatible processor")
            manifest.check(root)
        except (ValueError, OSError):
            if channel in required:
                raise ValueError(f"Required processor unavailable: {channel}") from None
            unavailable.append(channel)
        else:
            enabled.append(channel)
    return enabled, unavailable


def inspect_profile(profile: str, root: Path):
    config = yaml.safe_load(Path("profiles", profile + ".yaml").read_text())
    if config["profile"] != profile:
        raise ValueError("Mismatched profile")
    channels, unavailable = capabilities(config, root, {})
    if profile == "fixture":
        channels.extend(local_channels())
    return channels, unavailable


def local_channels():
    """Report installed local providers separately from production manifests."""
    from indexer.db.session import settings
    from indexer.media.grouping import face_method
    from indexer.policy.tracks import installed, voice_method
    from indexer.providers.grounding import available as rag_available
    from indexer.providers.local import enabled, speech_enabled
    from indexer.providers.mask import installed as masks_installed

    if settings.auth_mode != "local" or settings.profile != "fixture":
        return []
    channels = []
    if speech_enabled():
        channels.append("speech")
    if enabled("image"):
        channels.append("frame")
    if enabled("text_index"):
        channels.append("text_index")
    if enabled("reranker"):
        channels.append("reranker")
    if settings.object_backend == "local":
        channels.extend(
            kind
            for kind in ("face", "voice", "ocr", "sound", "object", "face_comparison")
            if installed(kind)
        )
        if "voice" in channels:
            channels.append("voice_" + voice_method())
        if "face_comparison" in channels:
            channels.append("face_dbscan")
            method = face_method()
            if method != "face_dbscan":
                channels.append(method)
            if installed("edgeface"):
                channels.append("edgeface")
        channels.append("scene")
        if rag_available():
            channels.append("rag")
        if masks_installed():
            channels.append("mask")
    return channels
