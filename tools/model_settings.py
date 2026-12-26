"""Catalog for explicit local-owner installs. A URL is only a lookup key."""

import json
import os
from pathlib import Path

from dotenv import dotenv_values

from indexer.db.session import settings
from indexer.policy import tracks
from indexer.providers import clips, grounding, local
from tools import setup_models as setup
from tools import track_models, weights

HF = "https://huggingface.co/"
LABELS = {
    "clip/gemma": ("Video clips", "EmbeddingGemma 2"),
    "clip/qwen": ("Video clips", "Qwen3-VL Embedding 2B"),
    "clip/off": ("Video clips", "Disabled"),
    "face/main": ("Face grouping", "SFace"),
    "face/hybrid": ("Face grouping", "SFace + EdgeFace Base"),
    "face/query-decompose": ("Face grouping", "ArcFace + EdgeFace + SFace"),
    "voice/auto": ("Speaker grouping", "Automatic"),
    "voice/eres2net": ("Speaker grouping", "ERes2Net"),
    "voice/wespeaker": ("Speaker grouping", "WeSpeaker"),
    "voice/hybrid": ("Speaker grouping", "ERes2Net + WeSpeaker"),
    "speech": ("Transcription", "Whisper"),
    "image": ("Frame search", "SigLIP 2"),
    "text_index": ("Transcript search", "BGE-M3"),
    "reranker": ("Text reranking", "MiniLM"),
    "clip-rerank": ("Visual reranking", "Qwen3-VL Reranker"),
    "rag": ("Evidence checks", "Qwen3-VL 2B"),
    "mask": ("Masks", "SAM 2.1 Tiny"),
    "object": ("Object detection", "YOLOX-S"),
    "sound": ("Sound events", "Zipformer"),
}


def sources():
    urls = {k: HF + v["repo"] for k, v in json.loads(weights.LOCK.read_bytes()).items()}
    for name, spec in setup.clip_models.MODELS.items():
        urls["clip-" + name] = HF + spec["model"]
    urls.update(rag=HF + setup.local_rag.MANIFEST["model"], mask=HF + "facebook/sam2.1-hiera-tiny")
    for name, files in track_models.WEIGHTS.items():
        urls[name] = track_models.FILES[files[-1] if name != "comparison" else files[0]][1]
    return urls


def compatible(family, value):
    if family == "clip":
        return value == "off" or (
            clips.allowed()
            and grounding.PYTHON.is_file()
            and local.PYTHON.is_file()
            and local.installed("image")
            and clips.reranker_available()
        )
    if family == "face":
        return (
            tracks.installed("face_comparison")
            and (value == "main" or tracks.installed("edgeface"))
            and (value != "query-decompose" or tracks.installed("buffalo_l"))
        )
    if family == "voice":
        return value == "auto" or all(
            tracks.installed(k)
            for k in (("wespeaker", "eres2net") if value == "hybrid" else (value,))
        )
    return False


def present(bundle):
    try:
        for name, spec in bundle.files.items():
            path = setup.destination(bundle, name)
            if (
                not path.is_file()
                or not (size := path.stat().st_size)
                or size != spec.get("size", size)
            ):
                return False
    except OSError:
        return False
    return True


def options():
    urls = sources()
    bundles = setup.selected([*setup.GROUPS["all"], "buffalo_l"], defaults=True)
    installed = {k: present(b) for k, b in bundles.items()}
    configured = dotenv_values(".env", interpolate=False)
    choices = {}
    for key, (task, label) in LABELS.items():
        family, _, value = key.partition("/")
        active = saved = blocked = False
        if value:
            env, variants = setup.SWITCHES[family]
            required = variants[value]
            current = getattr(settings, env.lower())
            active = current == value
            saved = configured.get(env, current) == value
            blocked = env in os.environ or not Path(".env").is_file() or Path(".env").is_symlink()
        else:
            required = (family,)
        missing = [k for k in required if not installed[k]]
        sizes = [
            spec.get(
                "size",
                tracks.MODELS.get("face_comparison" if k == "comparison" else k, {}).get(name),
            )
            for k in missing
            for name, spec in bundles[k].files.items()
        ]
        # Resolve the selected model itself. Several choices may share the
        # image encoder or reranker, neither should identify a clip encoder.
        primary = {
            "face/main": "comparison",
            "face/hybrid": "edgeface",
            "voice/eres2net": "voice",
            "voice/wespeaker": "wespeaker",
        }.get(key, key.replace("/", "-"))
        choices[key] = {
            "key": key,
            "task": task,
            "name": label,
            "url": urls.get(primary),
            "sources": [urls[k] for k in required if k in urls],
            "active": active,
            "saved": saved,
            "present": not missing,
            "bytes": sum(sizes) if all(sizes) else None,
            "manual": "buffalo_l" in missing,
            "downloadable": any(bundles[k].download for k in missing),
            "selectable": bool(value) and not blocked and not missing and compatible(family, value),
            "blocked": blocked,
        }
    return choices


def resolve(key, source=None):
    item = options().get(key)
    if not item or (source is not None and (not item["url"] or source != item["url"])):
        raise ValueError("Unrecognized release")
    return item


def apply(item, action):
    family, _, value = item["key"].partition("/")
    if action == "download":
        keys = setup.SWITCHES[family][1][value] if value else (family,)
        targets = setup.selected([k for k in keys if k != "buffalo_l"], defaults=True)
        if not targets or not item["downloadable"]:
            raise ValueError("No approved download")
        # Refuse existing links, including the staging names used by each installer.
        for bundle in targets.values():
            for name in bundle.files:
                path = setup.destination(bundle, name)
                for part in (
                    path,
                    path.with_suffix(".part"),
                    path.with_suffix(path.suffix + ".part"),
                    path.with_suffix(path.suffix + ".download"),
                ):
                    if part.is_symlink() or part.resolve() != Path.cwd() / part:
                        raise ValueError("Invalid installation target")
        setup.process("install", targets)
        setup.process("check", targets)
        return
    if action != "select" or not value or item["blocked"] or not compatible(family, value):
        raise ValueError("Unavailable adapter")
    # Recheck every digest, including shared dependencies, before changing .env.
    setup.swap(family, value, None)
