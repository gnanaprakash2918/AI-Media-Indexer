import asyncio
from datetime import timedelta
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from indexer.api.main import app
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.policy.decide import owner
from tools.seed import identity, seed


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
    for route in (
        "graph/evidence",
        "saved-searches",
        "jobs",
        "events",
        f"media/{uuid4()}",
        f"videos/{uuid4()}/playback",
    ):
        assert client.get(f"/api/v1/libraries/{other}/{route}").status_code == 404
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


def test_expired_session_loses_library_and_evidence_access():
    asyncio.run(seed())
    with TestClient(app, client=("127.0.0.1", 54321)) as client:
        response = client.post(
            "/api/v1/fixture/session", json={"alias": "reviewer"}, headers={"X-Indexer": "1"}
        )
        sid = UUID(response.cookies["indexer"])

        async def expire():
            async with engine.begin() as db:
                await db.execute(
                    t.sessions.update()
                    .where(t.sessions.c.id == sid)
                    .values(expires_at=func.now() - timedelta(seconds=1))
                )

        asyncio.run(expire())
        for suffix in ("session", "libraries", f"libraries/{identity('Studio')}/graph/evidence"):
            assert client.get("/api/v1/" + suffix).status_code == 401


def test_owner_requires_current_personal_binding_and_purpose_specific_grant():
    asyncio.run(seed())

    async def exercise():
        scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
        viewer = {**scope, "principal_id": identity("viewer")}
        participant = uuid4()
        async with engine.connect() as db:
            # Always roll back this isolated synthetic participant and its grants.
            now = await db.scalar(select(func.now()))
            past = now - timedelta(hours=1)
            future = now + timedelta(hours=1)
            await db.execute(
                t.participants.insert().values(**scope, id=participant, private_ref="binding-test")
            )
            binding = t.bindings.c.participant_id == participant
            await db.execute(
                t.bindings.insert().values(
                    **scope,
                    principal_id=viewer["principal_id"],
                    participant_id=participant,
                    state="verified",
                    verified_at=past,
                    expires_at=future,
                )
            )
            assert not await owner(db, viewer, participant, "diary")
            grant = t.grants.c.participant_id == participant
            await db.execute(
                t.grants.insert().values(
                    **scope,
                    participant_id=participant,
                    purpose="diary",
                    subject_scope="library",
                    state="active",
                    review_ref="fixture",
                    valid_from=past,
                    valid_to=future,
                )
            )
            assert await owner(db, viewer, participant, "diary")
            assert not await owner(db, viewer, participant, "export")
            for role in ("reviewer", "administrator", "operator"):
                assert not await owner(
                    db, {**scope, "principal_id": identity(role)}, participant, "diary"
                )
            await db.execute(t.bindings.update().where(binding).values(expires_at=now))
            assert not await owner(db, viewer, participant, "diary")
            await db.execute(t.bindings.update().where(binding).values(expires_at=future))
            await db.execute(t.grants.update().where(grant).values(valid_to=now))
            assert not await owner(db, viewer, participant, "diary")
            await db.execute(t.grants.update().where(grant).values(valid_to=future))
            assert await owner(db, viewer, participant, "diary")
            await db.execute(
                t.denials.insert().values(
                    **scope, opaque_subject_ref=str(participant), purpose="all", epoch=1
                )
            )
            assert not await owner(db, viewer, participant, "diary")
            await db.rollback()

    asyncio.run(exercise())
