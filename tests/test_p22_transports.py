"""The agent transports reuse existing policy checks and cannot retain answers."""

from unittest.mock import AsyncMock
from uuid import uuid4

import httpx

from indexer.api.deps import transaction
from indexer.api.main import create_app
from indexer.api.routes import agent
from indexer.db.session import engine, settings
from tools.seed import identity, seed


async def test_library_tools_and_task_receipts(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "fixture")
    await seed()
    app = create_app()
    async with engine.connect() as db:

        async def isolated():
            yield db

        app.dependency_overrides[transaction] = isolated
        base = f"libraries/{identity('Studio')}/"
        other = f"libraries/{identity('Workshop')}/"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
        ) as client:

            async def login(role):
                response = await client.post(
                    "fixture/session", headers={"X-Indexer": "1"}, json={"alias": role}
                )
                client.headers["X-CSRF"] = response.json()["csrf"]

            card = base + ".well-known/agent.json"
            assert (await client.get(card)).status_code == 401
            await login("reviewer")
            assert (await client.get(card)).status_code == 200
            rpc = {"id": 1, "jsonrpc": "2.0", "method": "tools/list"}
            tools = (await client.post(base + "mcp", json=rpc)).json()["result"]["tools"]
            assert {"search_media", "ask_vrag", "investigate_haven", "get_video_hierarchy"} == {
                tool["name"] for tool in tools
            }
            call = rpc | {
                "method": "tools/call",
                "params": {"name": "get_video_hierarchy", "arguments": {"video_id": str(uuid4())}},
            }
            assert (await client.post(base + "mcp", json=call)).status_code == 404
            call["params"]["arguments"]["library_id"] = str(identity("Workshop"))
            error = (await client.post(base + "mcp", json=call)).json()
            assert error["error"]["code"] == -32602
            answer = {
                "steps": [],
                "strategy": "caption",
                "state": "insufficient",
                "answer": None,
                "items": [],
                "limitations": [],
                "_private": "sensitive",
            }
            monkeypatch.setattr(agent, "ask", AsyncMock(return_value=answer))
            call["params"] = {"name": "investigate_haven", "arguments": {"question": "test"}}
            result = (await client.post(base + "mcp", json=call)).json()
            assert (
                "sensitive" not in str(result) and result["result"]["content"][0]["type"] == "text"
            )
            task = (await client.post(base + "a2a/tasks", json={"question": "test"})).json()
            assert "sensitive" not in str(task) and task["artifacts"]
            path = "a2a/tasks/" + task["id"]
            receipt = (await client.get(base + path)).json()
            assert receipt == {"id": task["id"], "status": {"state": "completed"}}
            assert (await client.get(other + path)).status_code == 404
            await login("viewer")
            assert (await client.post(other + "mcp", json=rpc)).status_code == 404
            assert (await client.get(base + path)).status_code == 404
            await db.rollback()
