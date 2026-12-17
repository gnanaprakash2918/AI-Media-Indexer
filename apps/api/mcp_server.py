from __future__ import annotations

import json
import sys
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.agent import run_haven_agent, run_vrag_qa
from apps.api.deps import get_app_settings, get_db_factory, get_object_store
from apps.api.routes.search import SearchRequest, _get_query_embedder, execute_hybrid_search
from packages.core.config import Settings, get_settings
from packages.core.db import Entity, Scene, VideoSummary, create_engine, create_session_factory, session_scope
from packages.core.storage import LocalObjectStore, ObjectStore
from packages.core.vector import QdrantVectorIndex

router = APIRouter(tags=["mcp"])

MCP_TOOLS = [
    {
        "name": "search_media",
        "description": "Hybrid EmbeddingGemma 2 (768-d) + Postgres lexical/temporal video search.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}},
            "required": ["query"],
        },
    },
    {
        "name": "ask_vrag",
        "description": "Fast single-hop multimodal Video RAG answer with timestamp citations.",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
    {
        "name": "investigate_haven",
        "description": "Deep HAVEN hierarchical Think-Act-Observe video investigation.",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string"}, "max_steps": {"type": "integer", "default": 8}},
            "required": ["question"],
        },
    },
    {
        "name": "get_video_hierarchy",
        "description": "Fetch Global Summary and Scenes for a video_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"video_id": {"type": "string"}},
            "required": ["video_id"],
        },
    },
    {
        "name": "name_entity",
        "description": "Assign a name and highlight color to a tracked entity_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "name": {"type": "string"},
                "color": {"type": "string", "default": "#ef4444"},
            },
            "required": ["entity_id", "name"],
        },
    },
]


class MCPJsonRpcRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: int | str | None = 1
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


async def dispatch_mcp_call(
    method: str,
    params: dict[str, Any],
    *,
    embedder: Any,
    qdrant: QdrantVectorIndex,
    db_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    settings: Settings,
) -> dict[str, Any]:
    if method == "initialize":
        return {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "ai-media-indexer-mcp", "version": "0.1.0"},
            "capabilities": {"tools": {}},
        }
    if method == "tools/list":
        return {"tools": MCP_TOOLS}
    if method == "tools/call":
        name = str(params.get("name", ""))
        args = dict(params.get("arguments") or {})
        if name == "search_media":
            res = await execute_hybrid_search(
                SearchRequest(query=str(args["query"]), limit=int(args.get("limit", 10))),
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                object_store=object_store,
                settings=settings,
            )
            payload: Any = res.model_dump(mode="json")
        elif name == "ask_vrag":
            rag = await run_vrag_qa(
                str(args["question"]),
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                object_store=object_store,
                settings=settings,
            )
            payload = {"answer": rag.answer, "citations": rag.citations, "model": rag.model}
        elif name == "investigate_haven":
            hav = await run_haven_agent(
                str(args["question"]),
                embedder=embedder,
                qdrant=qdrant,
                db_factory=db_factory,
                object_store=object_store,
                settings=settings,
                max_steps=int(args.get("max_steps", 8)),
            )
            payload = {"answer": hav.answer, "citations": hav.citations, "iterations": hav.iterations}
        elif name == "get_video_hierarchy":
            vid = uuid.UUID(str(args["video_id"]))
            async with session_scope(db_factory) as session:
                vs = await session.scalar(select(VideoSummary).where(VideoSummary.video_id == vid))
                scs = (await session.scalars(select(Scene).where(Scene.video_id == vid))).all()
                payload = {
                    "global_summary": vs.global_summary if vs else "",
                    "scenes": [{"title": s.title, "start_ms": s.start_ms, "end_ms": s.end_ms} for s in scs],
                }
        elif name == "name_entity":
            eid = uuid.UUID(str(args["entity_id"]))
            async with session_scope(db_factory) as session:
                ent = await session.scalar(select(Entity).where(Entity.id == eid))
                if ent is None:
                    raise ValueError("Entity not found")
                ent.name = str(args["name"])
                ent.color = str(args.get("color", "#ef4444"))
                ent.is_named = True
                payload = {"entity_id": str(ent.id), "name": ent.name, "color": ent.color}
        else:
            raise ValueError(f"Unknown MCP tool: {name}")
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}
    raise ValueError(f"Unsupported MCP method: {method}")


@router.post("/mcp")
async def mcp_http_endpoint(
    body: MCPJsonRpcRequest,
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
        result = await dispatch_mcp_call(
            body.method,
            body.params,
            embedder=embedder,
            qdrant=qdrant,
            db_factory=db_factory,
            object_store=object_store,
            settings=settings,
        )
        return {"jsonrpc": "2.0", "id": body.id, "result": result}
    except Exception as exc:
        return {"jsonrpc": "2.0", "id": body.id, "error": {"code": -32000, "message": str(exc)}}
    finally:
        if owns_qdrant:
            await qdrant.close()


async def run_mcp_stdio() -> None:
    """Line-delimited JSON-RPC stdio MCP server."""
    from apps.worker.adapters import EmbeddingGemma2Adapter

    settings = get_settings()
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    store = LocalObjectStore(settings.object_store_path)
    embedder = EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            req = MCPJsonRpcRequest.model_validate_json(raw)
            try:
                res = await dispatch_mcp_call(
                    req.method,
                    req.params,
                    embedder=embedder,
                    qdrant=qdrant,
                    db_factory=factory,
                    object_store=store,
                    settings=settings,
                )
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req.id, "result": res}) + "\n")
            except Exception as exc:
                sys.stdout.write(
                    json.dumps({"jsonrpc": "2.0", "id": req.id, "error": {"code": -32000, "message": str(exc)}}) + "\n"
                )
            sys.stdout.flush()
    finally:
        await qdrant.close()
        await engine.dispose()
