from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.agent.haven_loop import DEFAULT_MAX_AGENT_STEPS, HAVENLoopAgent
from apps.api.agent.tools import HAVENToolContext, VLLMAgentBridge
from apps.api.routes.ingest import get_db_session, get_object_store
from apps.api.routes.search import _get_qdrant_index, _get_session_factory
from packages.core.auth import ensure_library_authorized
from packages.core.db.models import Library
from packages.core.ports import ObjectStore

router = APIRouter(tags=["agent"])


class AgentQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    video_id: UUID | None = None
    max_steps: int = Field(default=DEFAULT_MAX_AGENT_STEPS, ge=1, le=20)
    require_visual_confirm: bool = True


class AgentChatCompatRequest(BaseModel):
    message: str = Field(min_length=1)
    library_id: UUID | None = None
    video_id: UUID | None = None
    session_id: str | None = None


class AgentCitationOut(BaseModel):
    video_id: str
    start_ms: int
    end_ms: int
    timecode: str
    label: str = ""
    url: str


class AgentStepOut(BaseModel):
    step: int
    thought: str
    tool: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


class AgentQueryResponse(BaseModel):
    answer: str
    citations: list[AgentCitationOut]
    steps: list[AgentStepOut]
    iterations: int
    model: str
    visual_confirmed: bool


@router.get("/agent/status")
async def get_agent_status(request: Request) -> dict[str, Any]:
    cfg = request.app.state.settings
    endpoint = str((cfg.profile_data or {}).get("vllm_endpoint") or "http://localhost:8001/v1")
    vlm_model = str(((cfg.profile_data or {}).get("models") or {}).get("vlm") or "Qwen/Qwen3-VL-2B-Instruct")
    return {
        "status": "ready",
        "model": vlm_model,
        "endpoint": endpoint,
        "tools": [
            "global_scene_browse_tool",
            "entity_search_tool",
            "clip_caption_search_wtime_tool",
            "clip_visual_search_wtime_tool",
            "clip_caption_inspect_tool",
            "visual_inspect_tool",
            "finish",
        ],
    }


@router.post("/libraries/{library_id}/agent/query", response_model=AgentQueryResponse)
async def run_library_agent_query(
    library_id: UUID,
    body: AgentQueryRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> AgentQueryResponse:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library {library_id} not found",
        )

    session_factory = _get_session_factory(request)
    q_index = _get_qdrant_index(request)
    cfg = request.app.state.settings
    vlm_model = str(((cfg.profile_data or {}).get("models") or {}).get("vlm") or "Qwen/Qwen3-VL-2B-Instruct")
    vlm_endpoint = str((cfg.profile_data or {}).get("vllm_endpoint") or "http://localhost:8001/v1")
    vlm_bridge = getattr(request.app.state, "agent_vlm_bridge", None) or VLLMAgentBridge(
        endpoint=vlm_endpoint,
        model_name=vlm_model,
    )

    ctx = HAVENToolContext(
        session_factory=session_factory,
        library_id=library_id,
        video_id=body.video_id,
        object_store=object_store,
        qdrant_index=q_index,
        bge_adapter=getattr(request.app.state, "bge_adapter", None),
        siglip_text_encoder=getattr(request.app.state, "siglip_text_encoder", None),
        vlm_bridge=vlm_bridge,
        settings=cfg,
    )
    agent = HAVENLoopAgent(
        ctx,
        llm=getattr(request.app.state, "agent_llm", None),
        max_steps=body.max_steps,
        require_visual_confirm_before_finish=body.require_visual_confirm,
    )
    res = await agent.run(body.query)
    return AgentQueryResponse(
        answer=res.answer,
        citations=[AgentCitationOut(**c) for c in res.citations],
        steps=[
            AgentStepOut(
                step=s.step,
                thought=s.thought,
                tool=s.tool,
                arguments=s.arguments,
                observation=s.observation,
            )
            for s in res.steps
        ],
        iterations=res.iterations,
        model=res.model,
        visual_confirmed=res.visual_confirmed,
    )


@router.post("/agent/chat")
async def compat_agent_chat(
    body: AgentChatCompatRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> dict[str, Any]:
    """Compatibility chat wrapper delegating to the 7-tool HAVEN agent."""
    lib_id = body.library_id
    if lib_id is None:
        first_lib = await session.scalar(select(Library.id).order_by(Library.created_at.asc()).limit(1))
        if first_lib is None:
            raise HTTPException(status_code=404, detail="No libraries exist yet")
        lib_id = first_lib
    ensure_library_authorized(request, lib_id)

    res = await run_library_agent_query(
        lib_id,
        AgentQueryRequest(query=body.message, video_id=body.video_id),
        request,
        session=session,
        object_store=object_store,
    )
    return {
        "response": res.answer,
        "citations": [c.model_dump() for c in res.citations],
        "steps": [s.model_dump() for s in res.steps],
        "iterations": res.iterations,
        "model": res.model,
    }


__all__ = [
    "AgentChatCompatRequest",
    "AgentQueryRequest",
    "AgentQueryResponse",
    "compat_agent_chat",
    "get_agent_status",
    "router",
    "run_library_agent_query",
]
