from __future__ import annotations

import uuid
from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.agent import run_haven_agent, run_vrag_qa
from apps.api.deps import get_app_settings, get_db_factory, get_object_store
from apps.api.routes.search import _get_query_embedder
from packages.core.config import Settings
from packages.core.storage import ObjectStore
from packages.core.vector import QdrantVectorIndex

router = APIRouter(tags=["a2a"])

_TASKS: dict[str, dict[str, Any]] = {}


class A2ATaskRequest(BaseModel):
    task_id: str | None = None
    question: str = Field(min_length=1)
    mode: Literal["vrag", "haven"] = "haven"
    video_ids: list[uuid.UUID] | None = None


@router.get("/.well-known/agent.json")
async def get_agent_card(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    """Zero-auth A2A agent card."""
    return {
        "name": "AI-Media-Indexer",
        "description": "Multimodal video search, entity tracking, diarization, vrag & HAVEN investigation agent.",
        "version": "0.1.0",
        "authentication": {"schemes": []},
        "capabilities": {"streaming": True, "stateTransitionHistory": True},
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["application/json", "text/plain"],
        "skills": [
            {"id": "vrag_qa", "name": "Fast Multimodal Video RAG", "model": settings.vllm_model},
            {"id": "haven_investigate", "name": "HAVEN Multi-Granularity Investigation"},
        ],
    }


@router.post("/a2a/tasks")
async def create_a2a_task(
    body: A2ATaskRequest,
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    task_id = body.task_id or str(uuid.uuid4())
    embedder = _get_query_embedder(request, settings)
    qdrant: QdrantVectorIndex = getattr(request.app.state, "qdrant_index", None) or QdrantVectorIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    owns_qdrant = getattr(request.app.state, "qdrant_index", None) is None
    try:
        if body.mode == "vrag":
            res = await run_vrag_qa(
                body.question,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                object_store=object_store,
                settings=settings,
                video_ids=body.video_ids,
            )
            artifact = {"answer": res.answer, "citations": res.citations, "model": res.model}
        else:
            res_h = await run_haven_agent(
                body.question,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                object_store=object_store,
                settings=settings,
                video_ids=body.video_ids,
            )
            artifact = {
                "answer": res_h.answer,
                "citations": res_h.citations,
                "iterations": res_h.iterations,
                "steps": [asdict(s) for s in res_h.steps],
            }

        task_record = {
            "id": task_id,
            "status": {"state": "completed"},
            "artifacts": [{"name": "answer", "parts": [{"type": "data", "data": artifact}]}],
        }
        _TASKS[task_id] = task_record
        return task_record
    finally:
        if owns_qdrant:
            await qdrant.close()


@router.get("/a2a/tasks/{task_id}")
async def get_a2a_task(task_id: str) -> dict[str, Any]:
    task = _TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="A2A task not found")
    return task
