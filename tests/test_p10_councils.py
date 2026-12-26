from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from indexer.api.main import create_app
from indexer.api.routes import councils
from indexer.db.session import settings


def test_council_modes_and_abstention():
    initial = councils.Roster()
    models = (
        councils.Model(name="one", model_id="v1", model_type="oss"),
        councils.Model(name="two", model_id="v2", model_type="commercial"),
    )
    roster = initial.model_copy(update={"councils": {"asr": models}})
    assert [m.name for m in roster.enabled("asr")] == ["one"]
    assert roster.vote("asr", {"one": 3})["choice"] == 3
    with pytest.raises(HTTPException):
        roster.vote("asr", {"two": 3})
    combined = roster.model_copy(update={"mode": "combined"})
    assert combined.vote("asr", {"one": 2, "two": 3})["choice"] is None
    assert combined.vote("asr", {"one": 2})["choice"] is None
    assert combined.vote("asr", {"one": 2, "two": 2})["choice"] == 2


def test_local_roster_is_per_library_and_operator_controlled(monkeypatch):
    import asyncio

    from tools.seed import seed

    monkeypatch.setattr(settings, "auth_mode", "local")
    asyncio.run(seed())
    client = TestClient(create_app(), client=("127.0.0.1", 5000))
    info = client.post("/api/v1/local/session", headers={"X-Indexer": "1"}).json()
    first, other = ["/api/v1/libraries/" + m["id"] + "/councils" for m in info["memberships"][:2]]
    target = first + "/asr/models"
    entry = {"model_id": "local-2", "name": "secondary", "model_type": "oss", "weight": 2}
    assert client.post(target, json=entry).status_code == 403
    client.headers["X-CSRF"] = info["csrf"]
    assert client.post(target, json=entry).status_code == 201
    assert client.post(target, json=entry).status_code == 409
    assert client.patch(target + "/secondary", json={"weight": -1}).status_code == 422
    assert client.get(first + "/asr/enabled").json()["models"][-1]["name"] == "secondary"
    assert client.post(first + "/asr/vote", json={"votes": {"secondary": 4}}).json()["choice"] == 4
    assert client.patch(target + "/secondary", json={"enabled": False}).status_code == 200
    assert client.put(first + "/mode", json={"mode": "commercial_only"}).status_code == 200
    assert not client.get(first + "/asr/enabled").json()["models"]
    assert "secondary" not in client.get(other).text
    assert client.get(f"/api/v1/libraries/{uuid4()}/councils").status_code == 404
