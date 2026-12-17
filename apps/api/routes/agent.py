from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.agent import AgentStepTrace, run_haven_agent, run_vrag_qa
from apps.api.deps import get_app_settings, get_db_factory, get_object_store
from apps.api.routes.search import _get_query_embedder
from packages.core.config import Settings
from packages.core.storage import ObjectStore
from packages.core.vector import QdrantVectorIndex

router = APIRouter(prefix="/agent", tags=["agent"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["vrag", "haven"] = "vrag"
    video_ids: list[uuid.UUID] | None = None
    max_steps: int = Field(default=8, ge=1, le=20)
    top_k: int = Field(default=6, ge=1, le=20)


@router.post("/ask")
async def ask_agent(
    body: AskRequest,
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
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
                top_k=body.top_k,
            )
            return {
                "mode": "vrag",
                "model": res.model,
                "answer": res.answer,
                "citations": res.citations,
                "hits": [h.model_dump(mode="json") for h in res.hits],
            }

        haven_res = await run_haven_agent(
            body.question,
            embedder=embedder,
            qdrant=qdrant,
            db_factory=db_factory,
            object_store=object_store,
            settings=settings,
            video_ids=body.video_ids,
            max_steps=body.max_steps,
        )
        return {
            "mode": "haven",
            "model": haven_res.model,
            "answer": haven_res.answer,
            "citations": haven_res.citations,
            "iterations": haven_res.iterations,
            "visual_confirmed": haven_res.visual_confirmed,
            "steps": [asdict(s) for s in haven_res.steps],
        }
    finally:
        if owns_qdrant:
            await qdrant.close()


@router.get("/ask/stream")
async def stream_agent(
    question: Annotated[str, Query(min_length=1)],
    request: Request,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    mode: Literal["vrag", "haven"] = "haven",
    max_steps: Annotated[int, Query(ge=1, le=20)] = 8,
) -> StreamingResponse:
    """SSE stream emitting live Think-Act-Observe steps and final grounded answer."""
    embedder = _get_query_embedder(request, settings)

    async def _gen() -> AsyncIterator[str]:
        qdrant = QdrantVectorIndex(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            dim=settings.embedding_dim,
        )
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _on_step(trace: AgentStepTrace) -> None:
            await queue.put(f"event: step\ndata: {json.dumps(asdict(trace))}\n\n")

        async def _worker() -> None:
            try:
                if mode == "vrag":
                    res = await run_vrag_qa(
                        question,
                        embedder=embedder,
                        qdrant=qdrant,
                        db_factory=db_factory,
                        object_store=object_store,
                        settings=settings,
                    )
                    payload = {
                        "mode": "vrag",
                        "model": res.model,
                        "answer": res.answer,
                        "citations": res.citations,
                    }
                else:
                    res_h = await run_haven_agent(
                        question,
                        embedder=embedder,
                        qdrant=qdrant,
                        db_factory=db_factory,
                        object_store=object_store,
                        settings=settings,
                        max_steps=max_steps,
                        on_step=_on_step,
                    )
                    payload = {
                        "mode": "haven",
                        "model": res_h.model,
                        "answer": res_h.answer,
                        "citations": res_h.citations,
                        "iterations": res_h.iterations,
                        "visual_confirmed": res_h.visual_confirmed,
                    }
                await queue.put(f"event: answer\ndata: {json.dumps(payload)}\n\n")
            finally:
                await qdrant.close()
                await queue.put(None)

        task = asyncio.create_task(_worker())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(_gen(), media_type="text/event-stream")
