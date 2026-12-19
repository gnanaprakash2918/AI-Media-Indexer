import asyncio

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from indexer.api.main import app
from indexer.db import tables as t
from indexer.db.session import engine
from tools.seed import seed


@pytest.mark.usefixtures("fixture_accounts")
def test_saved_definitions_are_private():
    asyncio.run(seed())
    client = TestClient(app, client=("127.0.0.1", 5000))

    def login(alias):
        row = client.post(
            "/api/v1/fixture/session", headers={"X-Indexer": "1"}, json={"alias": alias}
        ).json()
        return row["memberships"][0]["id"], {"X-CSRF": row["csrf"]}

    library, headers = login("reviewer")
    url = f"/api/v1/libraries/{library}/saved-searches"
    definition = {"query": "a synthetic phrase", "language": "und", "mode": "fast"}
    assert client.post(url, json=definition).status_code == 403
    entry = client.post(url, json=definition, headers=headers).json()
    target = url + "/" + entry["id"]

    async def inspect():
        async with engine.connect() as db:
            value = await db.scalar(
                select(t.saved_queries.c.encrypted_definition_ref).where(
                    t.saved_queries.c.id == entry["id"]
                )
            )
            assert value and definition["query"] not in value

    asyncio.run(inspect())
    assert entry in client.get(url).json()["items"]
    _, other = login("viewer")
    assert entry not in client.get(url).json()["items"]
    assert client.delete(target, headers=other).status_code == 404
    _, headers = login("reviewer")
    assert client.delete(target, headers=headers).status_code == 204
    assert entry not in client.get(url).json()["items"]
