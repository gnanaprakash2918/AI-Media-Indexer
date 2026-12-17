from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata describing a model component used by AI-Media-Indexer."""

    key: str
    repo_id: str
    kind: str
    env_var: str
    gated: bool
    profiles: tuple[str, ...]
    vram_hint: str
    notes: str


MODEL_REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="vlm-12b",
        repo_id="google/gemma-4-12b",
        kind="vllm",
        env_var="VLLM_MODEL",
        gated=True,
        profiles=("balanced-gpu", "cctv"),
        vram_hint="~24 GB VRAM (bf16) via vLLM",
        notes="Served via vLLM OpenAI API; can be swapped at runtime in Settings.",
    ),
    ModelSpec(
        key="vlm-27b",
        repo_id="google/gemma-4-27b",
        kind="vllm",
        env_var="VLLM_MODEL",
        gated=True,
        profiles=("max-accuracy",),
        vram_hint="~56 GB+ VRAM (bf16) or 2x24GB tensor-parallel via vLLM",
        notes="Highest-accuracy Gemma 4 VLM/LLM preset via vLLM.",
    ),
    ModelSpec(
        key="vlm-4b",
        repo_id="google/gemma-4-E4B-it",
        kind="vllm",
        env_var="VLLM_MODEL",
        gated=True,
        profiles=("fast-cpu",),
        vram_hint="~8-10 GB VRAM or remote OpenAI-compatible URL",
        notes="Lightweight Gemma 4 preset for edge GPUs or fast local dev.",
    ),
    ModelSpec(
        key="embed",
        repo_id="google/embeddinggemma-2",
        kind="huggingface",
        env_var="EMBEDDING_MODEL",
        gated=True,
        profiles=("fast-cpu", "balanced-gpu", "max-accuracy", "cctv"),
        vram_hint="~2-4 GB VRAM (must use bfloat16 or float32, never fp16)",
        notes="Unified 768-d multimodal text/vision/audio embedding model.",
    ),
    ModelSpec(
        key="asr-turbo",
        repo_id="Systran/faster-whisper-large-v3-turbo",
        kind="faster-whisper",
        env_var="ASR_MODEL",
        gated=False,
        profiles=("balanced-gpu", "max-accuracy", "cctv"),
        vram_hint="~2-3 GB VRAM (int8_float16 / float16)",
        notes="Primary CTranslate2 Silero-VAD + Whisper ASR.",
    ),
    ModelSpec(
        key="asr-small",
        repo_id="Systran/faster-whisper-small",
        kind="faster-whisper",
        env_var="ASR_MODEL",
        gated=False,
        profiles=("fast-cpu",),
        vram_hint="CPU int8 (~500 MB RAM)",
        notes="Fast CPU-friendly Whisper model.",
    ),
    ModelSpec(
        key="asr-indic-ta",
        repo_id="ai4bharat/indicconformer_stt_ta",
        kind="huggingface",
        env_var="ENABLE_TAMIL_INDIC_ROUTER",
        gated=False,
        profiles=("balanced-gpu", "max-accuracy"),
        vram_hint="~1 GB VRAM/RAM",
        notes="Optional Tamil/Indic Conformer refinement when Tamil script/speech is detected.",
    ),
    ModelSpec(
        key="diarize",
        repo_id="pyannote/speaker-diarization-3.1",
        kind="huggingface",
        env_var="ENABLE_DIARIZATION",
        gated=True,
        profiles=("balanced-gpu", "max-accuracy", "cctv"),
        vram_hint="~1 GB VRAM (falls back to energy-turn segmentation if unavailable)",
        notes="Requires accepting Hugging Face terms + HF_TOKEN.",
    ),
    ModelSpec(
        key="yolo",
        repo_id="yolov8n.pt",
        kind="ultralytics",
        env_var="ENABLE_ENTITY_TRACKING",
        gated=False,
        profiles=("balanced-gpu", "max-accuracy", "cctv"),
        vram_hint="< 500 MB VRAM",
        notes="Continuous ByteTrack person/object tracking.",
    ),
    ModelSpec(
        key="insightface",
        repo_id="buffalo_l",
        kind="insightface",
        env_var="ENABLE_ENTITY_TRACKING",
        gated=False,
        profiles=("balanced-gpu", "max-accuracy", "cctv"),
        vram_hint="~500 MB VRAM/RAM",
        notes="ArcFace face embeddings for person clustering & named entity tracking.",
    ),
    ModelSpec(
        key="ocr",
        repo_id="rapidocr-onnxruntime",
        kind="rapidocr",
        env_var="ENABLE_OCR",
        gated=False,
        profiles=("fast-cpu", "balanced-gpu", "max-accuracy", "cctv"),
        vram_hint="~200 MB RAM",
        notes="Selective changed-frame ONNX OCR.",
    ),
)


def select_models(
    *,
    profile: str,
    include_all: bool = False,
    skip_vlm: bool = False,
) -> list[ModelSpec]:
    """Select the model specs needed for a given profile or all profiles."""
    selected: list[ModelSpec] = []
    for spec in MODEL_REGISTRY:
        if skip_vlm and spec.kind == "vllm":
            continue
        if include_all or profile in spec.profiles:
            selected.append(spec)
    return selected


def build_env_overrides(
    models: list[ModelSpec],
    *,
    models_dir: Path,
    local_layout: bool,
) -> dict[str, str]:
    """Build recommended .env key-value pairs pointing to local folders or HF repo IDs."""
    env: dict[str, str] = {
        "EMBEDDING_DIM": "768",
        "EMBEDDING_DTYPE": "bfloat16",
    }
    for spec in models:
        target = (
            str((models_dir / spec.key).resolve())
            if local_layout and spec.kind in {"huggingface", "vllm", "faster-whisper"}
            else spec.repo_id
        )
        if spec.key.startswith("vlm-"):
            env.setdefault("VLLM_MODEL", target)
            env.setdefault("VLLM_BASE_URL", "http://localhost:8001/v1")
        elif spec.key == "embed":
            env["EMBEDDING_MODEL"] = target
        elif spec.key == "asr-turbo":
            env["ASR_MODEL"] = target if local_layout else "large-v3-turbo"
        elif spec.key == "asr-small":
            env.setdefault("ASR_MODEL", target if local_layout else "small")
    return env


def _download_huggingface(repo_id: str, dest: Path | None, token: str | None) -> str:
    from huggingface_hub import snapshot_download

    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(repo_id=repo_id, token=token, local_dir=str(dest))
    else:
        path = snapshot_download(repo_id=repo_id, token=token)
    return str(path)


def _download_ultralytics(weights_name: str, dest: Path | None) -> str:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    target = str(dest / weights_name) if dest is not None else weights_name
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
    YOLO(target)
    return target


def _download_insightface(pack_name: str, dest: Path | None) -> str:
    from insightface.app import FaceAnalysis  # type: ignore[import-not-found]

    root = str(dest) if dest is not None else str(Path.home() / ".insightface")
    app = FaceAnalysis(name=pack_name, root=root)
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return root


def _download_rapidocr() -> str:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

    RapidOCR()
    return "rapidocr-onnxruntime-cached"


def run_download(args: argparse.Namespace) -> dict[str, object]:
    models = select_models(
        profile=args.profile,
        include_all=args.all,
        skip_vlm=args.skip_vlm,
    )
    hf_token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    models_dir = Path(args.models_dir)
    env_overrides = build_env_overrides(
        models,
        models_dir=models_dir,
        local_layout=not args.use_hf_cache,
    )

    plan = [
        {
            **asdict(m),
            "target_path": (
                str(models_dir / m.key)
                if not args.use_hf_cache and m.kind in {"huggingface", "vllm", "faster-whisper"}
                else m.repo_id
            ),
            "token_ready": (not m.gated) or bool(hf_token),
        }
        for m in models
    ]

    prereqs = {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "hf_token_present": bool(hf_token),
    }

    if args.dry_run or args.verify_only:
        existing = {
            m.key: (models_dir / m.key).exists()
            for m in models
        }
        return {
            "mode": "verify-only" if args.verify_only else "dry-run",
            "profile": args.profile,
            "use_hf_cache": args.use_hf_cache,
            "prerequisites": prereqs,
            "models": plan,
            "local_dir_exists": existing,
            "recommended_env": env_overrides,
        }

    results: list[dict[str, str]] = []
    for spec in models:
        dest = None if args.use_hf_cache else (models_dir / spec.key)
        if spec.gated and not hf_token:
            results.append(
                {
                    "key": spec.key,
                    "repo_id": spec.repo_id,
                    "status": "skipped_missing_hf_token",
                    "detail": "Set --hf-token or HF_TOKEN after accepting license on Hugging Face.",
                }
            )
            continue
        try:
            if spec.kind in {"huggingface", "vllm", "faster-whisper"}:
                resolved = _download_huggingface(spec.repo_id, dest, hf_token)
            elif spec.kind == "ultralytics":
                resolved = _download_ultralytics(spec.repo_id, dest)
            elif spec.kind == "insightface":
                resolved = _download_insightface(spec.repo_id, dest)
            elif spec.kind == "rapidocr":
                resolved = _download_rapidocr()
            else:
                resolved = spec.repo_id
            results.append(
                {
                    "key": spec.key,
                    "repo_id": spec.repo_id,
                    "status": "ok",
                    "path": resolved,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "key": spec.key,
                    "repo_id": spec.repo_id,
                    "status": "error",
                    "detail": str(exc),
                }
            )

    return {
        "mode": "download",
        "profile": args.profile,
        "prerequisites": prereqs,
        "results": results,
        "recommended_env": env_overrides,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify AI-Media-Indexer models and generate .env overrides."
    )
    parser.add_argument(
        "--profile",
        choices=["fast-cpu", "balanced-gpu", "max-accuracy", "cctv"],
        default="balanced-gpu",
        help="Hardware profile whose models to fetch.",
    )
    parser.add_argument("--all", action="store_true", help="Include models from all profiles.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("./models"),
        help="Target local directory when downloading self-contained folders.",
    )
    parser.add_argument(
        "--use-hf-cache",
        action="store_true",
        help="Download into the standard Hugging Face cache instead of --models-dir.",
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Skip downloading Gemma 4 VLM weights (useful when pointing VLLM_BASE_URL remotely).",
    )
    parser.add_argument("--hf-token", default=None, help="Hugging Face token for gated repos.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print model plan and recommended .env values without downloading.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check local model folders, ffmpeg/ffprobe, and HF_TOKEN availability.",
    )
    args = parser.parse_args()

    output = run_download(args)
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
