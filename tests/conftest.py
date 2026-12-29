import pytest

from indexer.db.session import settings


@pytest.fixture
def fixture_accounts(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "fixture")


@pytest.fixture
def without_local_planner(monkeypatch):
    """Exercise the deterministic route independently of the developer's installed weights."""
    from indexer.api.routes import search

    monkeypatch.setattr(search.grounding, "available", lambda: False)
    monkeypatch.setattr(search, "enabled", lambda *args: False)


@pytest.fixture
async def search_catalog(monkeypatch):
    """Two pages of tied source times, isolated in a rolled-back transaction."""
    from uuid import uuid4

    from indexer.db import tables as t
    from indexer.db.session import engine

    monkeypatch.setattr(settings, "auth_mode", "local")
    monkeypatch.setattr(settings, "object_backend", "local")
    scope = {"tenant_id": uuid4(), "library_id": uuid4()}
    user = dict(**scope, principal_id=uuid4(), role="reviewer", epoch=0)
    videos = sorted(uuid4() for _ in range(130))
    revisions = [uuid4() for _ in videos]
    generation = uuid4()
    async with engine.connect() as db:
        await db.execute(t.tenants.insert().values(id=scope["tenant_id"]))
        await db.execute(
            t.libraries.insert().values(
                id=scope["library_id"], tenant_id=scope["tenant_id"], title="Synthetic"
            )
        )
        await db.execute(
            t.generations.insert().values(**scope, id=generation, state="active", model_set="test")
        )
        await db.execute(
            t.libraries.update()
            .where(t.libraries.c.id == scope["library_id"])
            .values(active_generation_id=generation)
        )
        await db.execute(
            t.sources.insert(),
            [
                dict(**scope, id=v, title="Synthetic", kind="video", state="published")
                for v in videos
            ],
        )
        await db.execute(
            t.revisions.insert(),
            [
                dict(
                    **scope,
                    id=r,
                    video_id=v,
                    version=1,
                    object_ref=str(r),
                    object_version="1",
                    size=1,
                    content_digest="0" * 64,
                    duration_ms=4000,
                )
                for v, r in zip(videos, revisions, strict=True)
            ],
        )
        await db.execute(
            t.reviews.insert(),
            [
                dict(
                    **scope,
                    revision_id=r,
                    start_ms=0,
                    end_ms=4000,
                    modality="all",
                    decision="nonpersonal",
                    reviewer=user["principal_id"],
                    purpose=purpose,
                    epoch=0,
                )
                for r in revisions
                for purpose in ("search", "playback", "process")
            ],
        )
        try:
            yield db, user, scope, generation, videos, revisions
        finally:
            from indexer.providers import local

            await local.shutdown()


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
