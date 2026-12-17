from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from apps.api.deps import get_app_settings
from packages.core.config import Settings

router = APIRouter(prefix="/system", tags=["system"])


class UpdateSettingsRequest(BaseModel):
    ami_profile: str | None = None
    vllm_base_url: str | None = None
    vllm_model: str | None = None
    vllm_api_key: str | None = None
    enable_entity_tracking: bool | None = None
    enable_diarization: bool | None = None
    enable_ocr: bool | None = None


@router.get("/settings")
async def get_runtime_settings(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    profiles_dir = Path(settings.profiles_dir)
    available = (
        sorted(p.stem for p in profiles_dir.glob("*.yaml"))
        if profiles_dir.exists()
        else []
    )
    return {
        "ami_profile": settings.ami_profile,
        "available_profiles": available,
        "vllm_base_url": settings.vllm_base_url,
        "vllm_model": settings.vllm_model,
        "has_vllm_api_key": bool(settings.vllm_api_key),
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "embedding_dtype": settings.embedding_dtype,
        "asr_model": settings.asr_model,
        "enable_tamil_indic_router": settings.enable_tamil_indic_router,
        "enable_entity_tracking": settings.enable_entity_tracking,
        "enable_diarization": settings.enable_diarization,
        "enable_ocr": settings.enable_ocr,
    }


@router.patch("/settings")
async def update_runtime_settings(
    body: UpdateSettingsRequest,
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    """Hot-swap vLLM URL/model (Gemma 4 or any OpenAI-compatible server) and toggles."""
    if body.ami_profile is not None:
        profile_path = Path(settings.profiles_dir) / f"{body.ami_profile}.yaml"
        if not profile_path.exists():
            raise HTTPException(status_code=400, detail=f"Unknown profile: {body.ami_profile}")
        settings.ami_profile = body.ami_profile
    if body.vllm_base_url is not None:
        settings.vllm_base_url = body.vllm_base_url.strip()
    if body.vllm_model is not None:
        settings.vllm_model = body.vllm_model.strip()
    if body.vllm_api_key is not None:
        settings.vllm_api_key = body.vllm_api_key
    if body.enable_entity_tracking is not None:
        settings.enable_entity_tracking = body.enable_entity_tracking
    if body.enable_diarization is not None:
        settings.enable_diarization = body.enable_diarization
    if body.enable_ocr is not None:
        settings.enable_ocr = body.enable_ocr

    request.app.state.settings = settings
    return await get_runtime_settings(settings)
