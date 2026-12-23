import pytest

from indexer.db.session import settings


@pytest.fixture
def fixture_accounts(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "fixture")


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    import asyncio
    import hashlib

    from fastapi.testclient import TestClient

    from indexer.api.main import create_app
    from tools.seed import seed

    asyncio.run(seed())
    monkeypatch.setattr(settings, "local_retrieval", False)
    monkeypatch.setattr(settings, "auth_mode", "local")
    monkeypatch.setattr(settings, "object_backend", "local")
    monkeypatch.setattr(settings, "media_root", tmp_path)
    client = TestClient(create_app(), client=("127.0.0.1", 9999))
    session = client.post("/api/v1/local/session", headers={"X-Indexer": "1"}).json()
    client.headers["X-CSRF"] = session["csrf"]
    root = "/api/v1/libraries/" + session["memberships"][0]["id"]

    def send(data, parent=None):
        body = {
            "display_name": "sample",
            "size_bytes": len(data),
            "media_kind": "subtitle" if parent else "media",
            "source_binding": parent,
        }
        row = client.post(root + "/uploads", json=body).raise_for_status().json()
        url = root + "/uploads/" + row["id"]
        digest = hashlib.sha256(data).hexdigest()
        client.put(
            url + "/parts/0",
            content=data,
            headers={"Digest": digest, "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"},
        ).raise_for_status()

        def finish(*sidecar_ids):
            return (
                client.post(
                    url + "/complete",
                    json={"digests": [digest], "sidecar_ids": list(sidecar_ids)},
                    headers={"Idempotency-Key": row["id"]},
                )
                .raise_for_status()
                .json()
            )

        return url, row["id"], finish

    return client, root, send
