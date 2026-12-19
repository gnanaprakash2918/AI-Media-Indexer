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
    # No inference worker has registered an approved model in this candidate.
    return capabilities(config, root, {})
