import asyncio
from datetime import timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from indexer.api.deps import transaction, within
from indexer.api.main import app, create_app
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.policy.decide import owner
from tools.seed import identity, seed

pytestmark = pytest.mark.usefixtures("fixture_accounts")


async def test_only_local_browser_origins_can_start_or_reuse_a_local_session(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "local")
    await seed()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
    ) as client:
        client.headers["X-Indexer"] = "1"
        for origin in (
            "null",
            "https://example.invalid",
            "http://localhost.invalid:5173",
            "http://[bad",
            "http://user@localhost",
            "http://localhost:bad",
        ):
            response = await client.post("local/session", headers={"Origin": origin})
            assert response.status_code == 404 and "set-cookie" not in response.headers
        login = await client.post("local/session", headers={"Origin": "http://localhost:5173"})
        client.headers["X-CSRF"] = login.raise_for_status().json()["csrf"]
        assert (
            await client.get("session", headers={"Origin": "https://example.invalid"})
        ).status_code == 401
        assert (
            await client.get("session", headers={"Origin": "http://[::1]:5173"})
        ).status_code == 200
        (await client.post("session/logout")).raise_for_status()


async def test_agent_dispatch_requires_session_csrf_membership_and_a_read_only_tool(monkeypatch):
    from unittest.mock import AsyncMock

    from indexer.api.routes import transports

    await seed()
    invoke = AsyncMock()
    monkeypatch.setattr(transports, "invoke", invoke)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
    ) as client:
        base = f"libraries/{identity('Studio')}/"
        task = {"question": "fixture"}
        rpc = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "write", "arguments": {}},
        }
        for method, path, data in (
            ("GET", ".well-known/agent.json", None),
            ("GET", f"a2a/tasks/{uuid4()}", None),
            ("POST", "a2a/tasks", task),
            ("POST", "mcp", rpc),
        ):
            assert (await client.request(method, base + path, json=data)).status_code == 401
        login = await client.post(
            "fixture/session", headers={"X-Indexer": "1"}, json={"alias": "viewer"}
        )
        for path, data in (("a2a/tasks", task), ("mcp", rpc)):
            assert (await client.post(base + path, json=data)).status_code == 403
        client.headers["X-CSRF"] = login.raise_for_status().json()["csrf"]
        other = f"libraries/{identity('Workshop')}/"
        assert (await client.post(other + "a2a/tasks", json=task)).status_code == 404
        assert "error" in (await client.post(base + "mcp", json=rpc)).json()
        (await client.post("session/logout")).raise_for_status()
        assert (await client.post(base + "a2a/tasks", json=task)).status_code == 401
        invoke.assert_not_awaited()


async def test_local_library_management_is_private_and_never_grants_identity(monkeypatch):
    await seed()
    api = create_app()
    async with engine.connect() as db:

        async def isolated():
            yield db

        api.dependency_overrides[transaction] = isolated
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://127.0.0.1/api/v1/"
        ) as client:
            login_headers = {"X-Indexer": "1"}
            login = await client.post(
                "fixture/session", headers=login_headers, json={"alias": "reviewer"}
            )
            client.headers["X-CSRF"] = login.json()["csrf"]
            title = {"name": " New library "}
            assert (await client.post("libraries", json=title)).status_code == 404
            monkeypatch.setattr(settings, "auth_mode", "local")
            login = await client.post("local/session", headers=login_headers)
            assert (await client.post("libraries", json=title)).status_code == 403
            client.headers["X-CSRF"] = login.json()["csrf"]
            for invalid in ({"name": "  "}, {"name": "x", "face_id_enabled": True}):
                assert (await client.post("libraries", json=invalid)).status_code == 422
            created = await client.post("libraries", json=title)
            assert created.status_code == 201
            item = created.json()
            assert item["title"] == "New library" and item["role"] == "reviewer"
            assert (await client.post("libraries", json=title)).status_code == 409
            assert (await client.patch(f"libraries/{uuid4()}", json=title)).status_code == 404
            url = "libraries/" + item["id"]
            assert (await client.patch(url, json={"name": "Studio"})).status_code == 409
            renamed = (await client.patch(url, json={"name": "Private"})).raise_for_status().json()
            assert renamed == item | {"title": "Private"}
            assert renamed in (await client.get("session")).json()["memberships"]
            assert (await client.get(url + "/videos")).json()["items"] == []
        await db.rollback()


@pytest.mark.parametrize("mode", ["local", "fixture"])
async def test_session_is_usable_as_soon_as_the_cookie_is_sent(monkeypatch, mode):
    await seed()
    monkeypatch.setattr(settings, "auth_mode", mode)
    base = "http://127.0.0.1/api/v1/"
    observed = []

    async def observe(scope, receive, send):
        async def check(message):
            if message["type"] == "http.response.start" and message["status"] == 200:
                # A second connection can use the cookie before the first
                # request finishes unwinding its dependencies.
                cookie = httpx.Headers(message["headers"])["set-cookie"].split(";", 1)[0]
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url=base
                ) as reader:
                    result = await reader.get("session", headers={"Cookie": cookie})
                    observed.append(result.status_code)
            await send(message)

        await app(scope, receive, check)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=observe), base_url=base
    ) as client:
        body = {"alias": "reviewer"} if mode == "fixture" else None
        response = await client.post(f"{mode}/session", headers={"X-Indexer": "1"}, json=body)
        response.raise_for_status()
    assert observed == [200]


def test_local_owner(monkeypatch):
    asyncio.run(seed())
    client = TestClient(app, client=("127.0.0.1", 54321))
    headers = {"X-Indexer": "1"}
    alias = "/api/v1/fixture/session"
    url = "/api/v1/local/session"
    assert client.post(alias, json={"alias": "viewer"}, headers=headers).status_code == 200
    monkeypatch.setattr(settings, "auth_mode", "local")
    assert client.get("/api/v1/session").status_code == 401
    assert client.post(alias, json={"alias": "administrator"}, headers=headers).status_code == 404
    assert client.post(url).status_code == 404
    assert TestClient(app).post(url, headers=headers).status_code == 404
    assert client.post(url, json={"alias": "viewer"}, headers=headers).status_code == 422
    for _ in range(2):
        session = client.post(url, headers=headers).raise_for_status().json()
        assert session["principal_id"] == str(identity("reviewer"))
        assert client.get("/api/v1/session").json() == session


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
    remote = TestClient(app, cookies=client.cookies, client=("192.0.2.1", 54321))
    assert remote.get("/api/v1/session").status_code == 401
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


@pytest.mark.parametrize("partial_denial", [False, True])
def test_withdrawal_invalidates_context_and_schedules_purge_once(partial_denial):
    async def exercise():
        await seed()
        app = create_app()
        tenant, library, person = uuid4(), uuid4(), uuid4()
        scope = {"tenant_id": tenant, "library_id": library}
        async with engine.connect() as db:
            fail_commit = False

            async def isolated():
                async with db.begin_nested():
                    yield db
                    if fail_commit:
                        raise RuntimeError("synthetic commit failure")

            # Keep the full request chain on a private, uncommitted tenant.
            app.dependency_overrides[transaction] = isolated
            await db.execute(t.tenants.insert().values(id=tenant))
            await db.execute(
                t.libraries.insert().values(
                    id=library, tenant_id=tenant, title="Withdrawal test", epoch=int(partial_denial)
                )
            )
            if partial_denial:
                await db.execute(
                    t.denials.insert().values(
                        **scope, opaque_subject_ref=str(person), purpose="export", epoch=1
                    )
                )
            for role in ("viewer", "reviewer"):
                await db.execute(
                    t.memberships.insert().values(
                        **scope, principal_id=identity(role), role=role, state="active"
                    )
                )
            await db.execute(
                t.participants.insert().values(**scope, id=person, private_ref="synthetic")
            )
            await db.execute(
                t.bindings.insert().values(
                    **scope,
                    principal_id=identity("viewer"),
                    participant_id=person,
                    state="verified",
                    expires_at=func.now() + timedelta(hours=1),
                )
            )
            await db.execute(
                t.grants.insert().values(
                    **scope,
                    participant_id=person,
                    purpose="diary",
                    subject_scope="library",
                    state="active",
                    review_ref="fixture",
                    valid_to=func.now() + timedelta(hours=1),
                )
            )
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://localhost/api/v1/"
            ) as client:
                root = f"libraries/{library}/"

                async def login(alias):
                    auth = await client.post(
                        "fixture/session", json={"alias": alias}, headers={"X-Indexer": "1"}
                    )
                    return {
                        "X-CSRF": auth.raise_for_status().json()["csrf"],
                        "Idempotency-Key": str(uuid4()),
                    }

                staff = await login("reviewer")
                assert (await client.post(root + "withdrawals", headers=staff)).status_code == 404
                headers = await login("viewer")
                permissions = root + "me/permissions"
                before = (await client.get(permissions)).raise_for_status().json()
                assert before["bound"] and not before["withdrawn"]
                saved = root + "saved-searches"
                (
                    await client.post(saved, headers=headers, json={"query": "test fixture"})
                ).raise_for_status()
                assert len((await client.get(saved)).json()["items"]) == 1
                fail_commit = True
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                    base_url=client.base_url,
                    cookies=client.cookies,
                ) as failing:
                    result = await failing.post(root + "withdrawals", headers=headers)
                    assert result.status_code == 500
                fail_commit = False
                assert not (await client.get(permissions)).json()["withdrawn"]
                response = (
                    (await client.post(root + "withdrawals", headers=headers))
                    .raise_for_status()
                    .json()
                )
                again = (
                    (await client.post(root + "withdrawals", headers=headers))
                    .raise_for_status()
                    .json()
                )
                assert response == again and response["state"] == "restricted"
                after = (await client.get(permissions)).raise_for_status().json()
                assert after["withdrawn"] and int(after["epoch"]) == int(before["epoch"]) + 1
                assert (await client.get(saved)).json()["items"] == []
                assert sorted(
                    await db.scalars(select(t.denials.c.purpose).where(within(t.denials, scope)))
                ) == (["all", "export"] if partial_denial else ["all"])
                for table in (t.invalidations, t.purge_tasks, t.outbox):
                    assert (
                        await db.scalar(
                            select(func.count()).select_from(table).where(within(table, scope))
                        )
                        == 1
                    )
                assert (
                    await db.scalar(select(t.grants.c.state).where(within(t.grants, scope)))
                    == "withdrawn"
                )
                assert (
                    await db.scalar(select(t.outbox.c.topic).where(within(t.outbox, scope)))
                    == "policy.changed"
                )
            await db.rollback()

    asyncio.run(exercise())


async def test_latest_revision_only_never_reuses_an_older_approval():
    from indexer.api.deps import latest_revision

    await seed()
    actor = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    video = uuid4()
    async with engine.connect() as db:
        await db.execute(
            t.sources.insert().values(
                **actor, id=video, title="Generated", kind="video", state="published"
            )
        )
        revisions = [uuid4(), uuid4()]
        for version, key in enumerate(revisions, 1):
            await db.execute(
                t.revisions.insert().values(
                    **actor,
                    id=key,
                    video_id=video,
                    version=version,
                    object_ref=str(key),
                    object_version=str(version),
                    size=1,
                    content_digest="0" * 64,
                    duration_ms=4000,
                )
            )
            query = select(t.revisions.c.id).where(
                latest_revision(actor), t.revisions.c.video_id == video
            )
            assert (await db.execute(query)).scalars().all() == [key]
        other = dict(actor, library_id=identity("Workshop"))
        assert not await db.scalar(
            select(t.revisions.c.id).where(latest_revision(other), t.revisions.c.video_id == video)
        )
        await db.rollback()


async def test_projection_cleanup_is_scoped_resumable_and_idempotent(search_catalog):
    from indexer.storage.withdrawal import drain

    db, _user, scope, _, _, revisions = search_catalog
    person, denial, task = uuid4(), uuid4(), uuid4()
    await db.execute(t.participants.insert().values(**scope, id=person, private_ref="fixture"))
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[0])
        .values(participant_id=person)
    )
    await db.execute(
        t.libraries.update().where(t.libraries.c.id == scope["library_id"]).values(epoch=1)
    )
    await db.execute(
        t.denials.insert().values(
            **scope, id=denial, opaque_subject_ref=str(person), purpose="all", epoch=1
        )
    )
    await db.execute(
        t.purge_tasks.insert().values(
            **scope, id=task, denial_id=denial, sink="projections", status="pending", cursor="0"
        )
    )
    await db.execute(
        t.frame_batches.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                space="fixture",
                ordinal=n,
                times_ms=[1],
                embeddings=bytes(3072),
            )
            for r in revisions[:2]
            for n in range(2)
        ],
    )

    async def count(table):
        return await db.scalar(select(func.count()).select_from(table).where(within(table, scope)))

    async with db.begin_nested() as tx:
        await drain(db, task, batch=1)
        assert await count(t.frame_batches) == 3
        assert not await count(t.purge_receipts)
        await tx.rollback()
    assert await count(t.frame_batches) == 4
    for _ in range(4):
        await drain(db, task, batch=1)
    assert await count(t.frame_batches) == 2
    assert set(
        await db.scalars(
            select(t.frame_batches.c.revision_id).where(within(t.frame_batches, scope))
        )
    ) == {revisions[1]}
    assert (
        await db.scalars(
            select(t.purge_receipts.c.confirmed_count).where(within(t.purge_receipts, scope))
        )
    ).all() == [2]
