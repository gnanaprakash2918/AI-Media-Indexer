import asyncio

from fastapi.testclient import TestClient

from indexer.api.main import app
from tools.seed import seed


def test_access():
    asyncio.run(seed())
    client = TestClient(app, client=("127.0.0.1", 54321))
    assert client.get("/api/v1/session").status_code == 401

    def login(actor):
        return client.post(
            "/api/v1/fixture/session", json={"alias": actor}, headers={"X-Indexer": "1"}
        ).json()

    staff = login("reviewer")
    assert len(staff["memberships"]) == 2
    other = staff["memberships"][1]["id"]
    viewer = login("viewer")
    assert len(viewer["memberships"]) == 1
    assert client.get(f"/api/v1/libraries/{other}/capabilities").status_code == 404
    assert client.get(f"/api/v1/libraries/{other}/videos").status_code == 404
    assert (
        client.post(
            f"/api/v1/libraries/{other}/search",
            json={"query": "unrelated"},
            headers={"X-CSRF": viewer["csrf"]},
        ).status_code
        == 404
    )
    assert client.post("/api/v1/session/logout").status_code == 403
    assert (
        client.post("/api/v1/session/logout", headers={"X-CSRF": viewer["csrf"]}).status_code == 204
    )
    assert client.get("/api/v1/libraries").status_code == 401
    assert (
        TestClient(app)
        .post("/api/v1/fixture/session", json={"alias": "viewer"}, headers={"X-Indexer": "1"})
        .status_code
        == 404
    )
