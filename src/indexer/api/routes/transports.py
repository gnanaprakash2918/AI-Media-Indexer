"""Read-only compatibility with the earlier local MCP and A2A clients."""

import json
from collections import OrderedDict
from time import monotonic
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import Depends, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import Field, TypeAdapter

from indexer.api.deps import current, library, require, transaction
from indexer.domain.types import Contract

from . import agent, hierarchy, search
from .search_contracts import AgentResult, SearchResult

public_answer = TypeAdapter(AgentResult)


class Message(Contract):
    jsonrpc: Literal["2.0"]
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class Outline(Contract):
    video_id: UUID
    at_ms: int = Field(default=0, ge=0)


class QuickQuestion(Contract):
    question: str = Field(min_length=1, max_length=4096)
    video_id: UUID | None = None


class Task(Contract):
    question: str = Field(min_length=1, max_length=4096)
    mode: Literal["vrag", "haven"] = "haven"
    video_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=1)


TOOLS: dict[str, tuple[str, type[Contract]]] = {
    "search_media": ("Search current reviewed evidence", search.Search),
    "get_video_hierarchy": ("Inspect a recording's chapters and events", Outline),
    "ask_vrag": ("Fast search with local citations", QuickQuestion),
    "investigate_haven": ("Run the local corrective evidence review", agent.Question),
}


async def answer(question, request, user, db):
    result = await agent.ask(question, request, user, db)
    return public_answer.validate_python(result)


async def invoke(body, request, user, db):
    if isinstance(body, Outline):
        return await hierarchy.hierarchy(body.video_id, body.at_ms, user, db)
    if isinstance(body, QuickQuestion):
        body = search.Search(
            query=body.question,
            filters=search.Filters(video_ids=(body.video_id,) if body.video_id else ()),
        )
    if isinstance(body, search.Search):
        raw = await search.search(body, user, db, request=request)
        return SearchResult.model_validate(raw).model_dump(mode="json", exclude_unset=True)
    return await answer(body, request, user, db)


@library.post("/mcp")
async def mcp(
    body: Message,
    request: Request,
    response: Response,
    user=Depends(require("read")),
    db=Depends(transaction),
):
    response.headers["Cache-Control"] = "no-store"
    envelope = {"jsonrpc": "2.0", "id": body.id}
    if body.method == "notifications/initialized" and body.id is None:
        return Response(status_code=202)
    if body.method == "initialize":
        return envelope | {
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "ai-media-indexer", "version": "1.0"},
                "capabilities": {"tools": {}},
            }
        }
    if body.method == "ping":
        return envelope | {"result": {}}
    if body.method == "tools/list":
        return envelope | {
            "result": {
                "tools": [
                    {
                        "name": name,
                        "description": description,
                        "inputSchema": schema.model_json_schema(),
                    }
                    for name, (description, schema) in TOOLS.items()
                ]
            }
        }
    if body.method != "tools/call":
        return envelope | {"error": {"code": -32601, "message": "Unknown method"}}
    name = body.params.get("name")
    try:
        if not isinstance(name, str) or name not in TOOLS:
            raise ValueError
        args = TOOLS[name][1].model_validate(body.params.get("arguments"))
    except ValueError:
        return envelope | {"error": {"code": -32602, "message": "Invalid tool or arguments"}}
    data = await invoke(args, request, user, db)
    text = json.dumps(jsonable_encoder(data), allow_nan=False, ensure_ascii=False)
    return envelope | {"result": {"content": [{"type": "text", "text": text}]}}


@library.get("/.well-known/agent.json")
async def agent_card(user=Depends(require("read"))):
    return {
        "name": "AI-Media-Indexer",
        "version": "1.0",
        "authentication": {"schemes": ["session"]},
        "capabilities": {"streaming": False, "stateTransitionHistory": False},
        "skills": [
            {"id": "vrag", "name": "Reviewed evidence"},
            {"id": "haven", "name": "Corrective search"},
        ],
        "description": "One library or recording. Answers are returned once. Status expires after five minutes.",
    }


def receipts(request: Request) -> OrderedDict:
    # Status only. Never persist the question, artifacts, snippets or media handles.
    if not hasattr(request.app.state, "task_receipts"):
        request.app.state.task_receipts = OrderedDict()
    entries = request.app.state.task_receipts
    now = monotonic()
    while entries and next(iter(entries.values())) <= now:
        entries.popitem(last=False)
    return entries


def receipt_key(task_id, user, session):
    return (task_id, session.id, user["principal_id"], user["library_id"], user["epoch"])


@library.get("/a2a/tasks/{task_id}")
async def task_status(
    task_id: UUID,
    request: Request,
    response: Response,
    user=Depends(require("read")),
    session=Depends(current),
):
    response.headers["Cache-Control"] = "no-store"
    if receipt_key(task_id, user, session) not in receipts(request):
        raise HTTPException(404)
    return {"id": task_id, "status": {"state": "completed"}}


@library.post("/a2a/tasks")
async def create_task(
    body: Task,
    request: Request,
    response: Response,
    user=Depends(require("read")),
    db=Depends(transaction),
    session=Depends(current),
):
    response.headers["Cache-Control"] = "no-store"
    video_id = body.video_ids[0] if body.video_ids else None
    strategy = QuickQuestion if body.mode == "vrag" else agent.Question
    result = await invoke(strategy(question=body.question, video_id=video_id), request, user, db)
    key = uuid4()
    entries = receipts(request)
    entries[receipt_key(key, user, session)] = monotonic() + 300
    if len(entries) > 1024:
        entries.popitem(last=False)
    return {
        "id": key,
        "status": {"state": "completed"},
        "artifacts": [{"name": "answer", "parts": [{"type": "data", "data": result}]}],
    }
