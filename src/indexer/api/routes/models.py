"""Local owner actions. No remote inference, arbitrary URLs or file paths."""

import asyncio
from importlib import import_module
from pathlib import Path
from typing import Literal

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from indexer.api.deps import library, require
from indexer.db.session import settings


def management_enabled():
    return (
        settings.auth_mode == "local"
        and settings.profile == "fixture"
        and settings.object_backend == "local"
        and Path("tools/setup_models.py").is_file()
    )


class ModelAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["download", "select"]
    key: str = Field(min_length=1, max_length=64)
    source: str | None = Field(default=None, max_length=512)
    accepted: StrictBool = False


def owner(request: Request, user=Depends(require("review"))):
    if (
        not management_enabled()
        or not request.client
        or request.client.host not in ("127.0.0.1", "::1")
    ):
        raise HTTPException(404)


@library.get("/models", dependencies=[Depends(owner)])
async def catalog(request: Request):
    # The installer ships with the local checkout only, outside the API wheel.
    installer = import_module("tools.model_settings")
    try:
        items = await asyncio.to_thread(installer.options)
    except (OSError, ValueError, KeyError):
        raise HTTPException(503) from None
    return {
        "items": list(items.values()),
        "operation": getattr(request.app.state, "model_operation", None),
    }


@library.post("/models", status_code=202, dependencies=[Depends(owner)])
async def change_model(request: Request, body: ModelAction):
    installer = import_module("tools.model_settings")
    if body.action == "download" and not body.accepted:
        raise HTTPException(422)
    try:
        item = await asyncio.to_thread(installer.resolve, body.key, body.source)
    except (OSError, ValueError, KeyError):
        raise HTTPException(422) from None
    if not item["downloadable" if body.action == "download" else "selectable"]:
        raise HTTPException(409)
    state = request.app.state
    previous = getattr(state, "model_task", None)
    if previous and not previous.done():
        raise HTTPException(429)
    operation = {"key": body.key, "action": body.action, "state": "running"}

    def finish(task):
        # Download errors may include signed URLs or absolute paths.
        operation["state"] = "failed" if task.cancelled() or task.exception() else "complete"

    state.model_operation = operation
    state.model_task = asyncio.create_task(asyncio.to_thread(installer.apply, item, body.action))
    state.model_task.add_done_callback(finish)
    return operation
