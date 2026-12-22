"""Local weight selection shared by the application and isolated Python runtimes."""

import hashlib
import json
import re
from pathlib import Path

LOCK = Path("profiles/weights.json")
ROOT = Path(".local/models")
OVERRIDES = Path(".local/model-overrides.json")


def revision(files: dict) -> str:
    # Bind the tokenizer and preprocessing files as well as the model itself.
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return "local-" + hashlib.sha256(canonical).hexdigest()


def overrides() -> dict:
    if not OVERRIDES.exists():
        return {}
    selected = json.loads(OVERRIDES.read_bytes())
    if not isinstance(selected, dict) or not all(isinstance(v, dict) for v in selected.values()):
        raise ValueError("Invalid local model selections")
    return selected


def manifest() -> dict:
    defaults = json.loads(LOCK.read_bytes())
    for key, item in overrides().items():
        if key not in defaults:
            raise ValueError("Unknown local model selection")
        files = item.get("files")
        if (
            not isinstance(files, dict)
            or files.keys() != defaults[key]["files"].keys()
            or not isinstance(item.get("license"), str)
            or not item["license"].strip()
            or item.get("revision") != revision(files)
            or any(
                not isinstance(entry, dict)
                or type(entry.get("size")) is not int
                or entry["size"] <= 0
                or not isinstance(entry.get("oid"), str)
                or not re.fullmatch("[a-f0-9]{64}", entry["oid"])
                for entry in files.values()
            )
        ):
            raise ValueError(f"Invalid local model selection for {key}")
        defaults[key] = item
    return defaults


def directory(channel: str, spec: dict, root: Path = ROOT) -> Path:
    return root / channel / spec["revision"]
