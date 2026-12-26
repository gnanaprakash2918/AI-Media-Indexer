from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes.uploads import byte_range
from indexer.media.probe import probe
from tools.make_fixture import make

pytestmark = pytest.mark.usefixtures("fixture_accounts")


def test_cancel_disposes_bound_unattached_subtitle_and_preserves_other_upload(transfer, tmp_path):
    client, _, send = transfer
    other, _, _ = send(b"keep")
    movie, uid, _ = send(b"discard")
    _, _, side = send(b"unused", uid)
    side()
    assert client.delete(movie).status_code == 204
    assert client.get(movie).json()["received_parts"] == {}
    assert client.get(other).json()["received_parts"]
    assert [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()] == [b"keep"]


def test_completed_upload_replays_after_cleanup_and_deletes_with_unused_child(transfer, tmp_path):
    client, root, send = transfer
    movie, uid, finish = send(b"sample")
    url, _, _ = send(b"abandoned", uid)
    assert client.delete(url).status_code == 204
    result = finish()
    assert finish() == result and client.get(movie).json()["received_parts"]
    assert not list((tmp_path / "stage").glob("*"))
    assert client.delete(root + "/videos/" + result["video_id"]).status_code == 204
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_expired_upload_cleanup(transfer, tmp_path, monkeypatch):
    import asyncio
    from uuid import UUID

    from sqlalchemy import func

    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.storage import discard

    client, _, send = transfer
    movie, uid, _ = send(b"expired")

    async def expire():
        async with engine.begin() as db:
            await db.execute(
                t.uploads.update().where(t.uploads.c.id == UUID(uid)).values(expires_at=func.now())
            )
        [task] = await discard.expire(UUID(uid))
        with monkeypatch.context() as delayed:

            def busy(keys):
                raise PermissionError

            delayed.setattr(discard, "remove", busy)
            await discard.drain(task)
            assert list((tmp_path / "stage").glob("*"))
        await discard.drain(task)

    asyncio.run(expire())
    assert client.get(movie).status_code == 404
    assert not list((tmp_path / "stage").glob("*"))


def test_review_retry_returns_original_job_and_rejects_changed_input(transfer, tmp_path):
    client, root, send = transfer
    make(tmp_path / "fixtures")
    _, _, finish = send((tmp_path / "fixtures/lantern.mp4").read_bytes())
    url = root + "/videos/" + finish()["video_id"] + "/review"
    body = {"expected_revision": 0, "decision": "reviewed_local_nonpersonal"}
    key = {"Idempotency-Key": uuid4().hex}
    approved = client.post(url, json=body, headers=key).raise_for_status().json()
    assert client.post(url, json=body, headers=key).raise_for_status().json() == approved
    assert client.post(url, json=dict(body, analyses=["scene"]), headers=key).status_code == 409
    assert client.post(url, json=body, headers={"Idempotency-Key": uuid4().hex}).status_code == 412
    client.post(
        root + "/jobs/" + approved["job_id"] + "/actions",
        json={"action": "cancel", "expected_revision": 0},
    ).raise_for_status()
    client.delete(url.removesuffix("/review")).raise_for_status()


async def test_upload_visible_to_the_next_request_before_acknowledgement():
    import json
    from uuid import UUID

    import httpx
    from sqlalchemy import select

    from indexer.api.main import create_app
    from indexer.db import tables as t
    from indexer.db.session import engine
    from tools.seed import seed

    await seed()
    app = create_app()
    observed = []

    async def observe(scope, receive, send):
        async def check(message):
            if scope["path"].endswith("/uploads") and message["type"] == "http.response.body":
                uid = UUID(json.loads(message["body"])["id"])
                async with engine.connect() as reader:
                    state = await reader.scalar(
                        select(t.uploads.c.state).where(t.uploads.c.id == uid)
                    )
                    observed.append(state)
            await send(message)

        await app(scope, receive, check)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=observe), base_url="http://127.0.0.1/api/v1/"
    ) as client:
        login = await client.post(
            "fixture/session", headers={"X-Indexer": "1"}, json={"alias": "reviewer"}
        )
        session = login.raise_for_status().json()
        client.headers["X-CSRF"] = session["csrf"]
        path = "libraries/" + session["memberships"][0]["id"] + "/uploads"
        response = await client.post(
            path, json={"display_name": "sample", "media_kind": "media", "size_bytes": 6}
        )
        uid = response.raise_for_status().json()["id"]
        (await client.delete(f"{path}/{uid}")).raise_for_status()
    assert observed == ["open"]


def test_probe(tmp_path):
    make(tmp_path)
    media = tmp_path / "lantern.mp4"
    info = probe(media)
    assert info["duration_ms"] == 14000
    assert len(info["streams"]) == 1
    assert info["streams"][0]["width"] == 320
    with pytest.raises(FileExistsError):
        make(tmp_path)
    assert byte_range("bytes=2-4", 6) == (2, 5)
    assert byte_range("bytes=-2", 6) == (4, 6)
    with pytest.raises(HTTPException):
        byte_range("bytes=7-", 6)


def test_resume_across_api_instances(monkeypatch):
    import asyncio
    import hashlib

    from fastapi.testclient import TestClient

    from indexer.api.main import create_app
    from indexer.db.session import settings
    from tools.seed import seed

    asyncio.run(seed())
    monkeypatch.setattr(settings, "max_inflight_bytes", 3)
    client = TestClient(create_app(), client=("127.0.0.1", 9999))
    session = client.post(
        "/api/v1/fixture/session", headers={"X-Indexer": "1"}, json={"alias": "reviewer"}
    ).json()
    root = "/api/v1/libraries/" + session["memberships"][0]["id"] + "/uploads"
    headers = {"X-CSRF": session["csrf"]}
    start_headers = {**headers, "Idempotency-Key": uuid4().hex}
    body = {"size_bytes": 6, "media_kind": "media", "display_name": "sample"}
    upload = client.post(root, json=body, headers=start_headers).json()
    url = root + "/" + upload["id"]

    def put(client, index, data):
        return client.put(
            url + "/parts/" + str(index),
            content=data,
            headers={
                **headers,
                "Content-Range": f"bytes {3 * index}-{3 * index + 2}/6",
                "Digest": hashlib.sha256(data).hexdigest(),
            },
        )

    assert put(client, 0, b"abc").status_code == 200
    reopened = TestClient(create_app(), cookies=client.cookies, client=("127.0.0.1", 9999))
    assert reopened.get(url).json()["received_parts"] == {"0": hashlib.sha256(b"abc").hexdigest()}
    retry = reopened.post(root, json=body, headers=start_headers)
    assert retry.status_code == 201
    assert retry.json() == reopened.get(url).json()
    for change in [{"size_bytes": 9}, {"display_name": "other"}, {"language": "es"}]:
        assert (
            reopened.post(root, json={**body, **change}, headers=start_headers).status_code == 409
        )
    assert put(reopened, 0, b"abc").status_code == 200
    assert put(reopened, 0, b"xxx").status_code == 409
    assert put(reopened, 1, b"def").status_code == 200
    assert reopened.delete(url, headers=headers).status_code == 204
    assert put(client, 0, b"abc").status_code == 409
    assert client.post(root, json=body, headers=start_headers).status_code == 409


def test_completion_replays_the_original_result_and_rejects_different_subtitles():
    import asyncio
    import hashlib

    from fastapi.testclient import TestClient

    from indexer.api.main import create_app
    from tools.seed import seed

    asyncio.run(seed())
    client = TestClient(create_app(), client=("127.0.0.1", 9999))
    session = (
        client.post(
            "/api/v1/fixture/session", headers={"X-Indexer": "1"}, json={"alias": "reviewer"}
        )
        .raise_for_status()
        .json()
    )
    root = "/api/v1/libraries/" + session["memberships"][0]["id"] + "/uploads"
    client.headers["X-CSRF"] = session["csrf"]
    data = b"test"
    digest = hashlib.sha256(data).hexdigest()

    def part(kind, binding=None):
        uid = (
            client.post(
                root,
                json={
                    "size_bytes": 4,
                    "media_kind": kind,
                    "display_name": kind,
                    "source_binding": binding,
                },
                headers={"Idempotency-Key": uuid4().hex},
            )
            .raise_for_status()
            .json()["id"]
        )
        client.put(
            root + "/" + uid + "/parts/0",
            content=data,
            headers={"Digest": digest, "Content-Range": "bytes 0-3/4"},
        ).raise_for_status()
        return uid

    def finish(uid, sides):
        return client.post(
            root + "/" + uid + "/complete",
            json={"digests": [digest], "sidecar_ids": sides},
            headers={"Idempotency-Key": uid},
        )

    movie = part("media")
    subtitle = part("subtitle", movie)
    side_result = finish(subtitle, []).raise_for_status().json()
    original = finish(movie, [subtitle]).raise_for_status().json()
    assert finish(movie, []).status_code == 409
    assert finish(movie, [str(uuid4())]).status_code == 409
    assert finish(subtitle, [movie]).status_code == 409
    assert finish(movie, [subtitle]).raise_for_status().json() == original
    assert finish(subtitle, []).raise_for_status().json() == side_result


async def test_older_asset_cannot_be_read_after_revision_change(tmp_path, monkeypatch):
    import io

    from sqlalchemy import select
    from starlette.requests import Request

    from indexer.api.routes.uploads import media
    from indexer.db import tables as t
    from indexer.db.session import engine, settings
    from indexer.storage.local import Local
    from tools.seed import identity, seed

    await seed()
    monkeypatch.setattr(settings, "media_root", tmp_path)
    monkeypatch.setattr(settings, "object_backend", "local")
    store = Local(tmp_path)
    key = store.promote(store.put_staged(io.BytesIO(b"test")))
    size, version = store.stat(key)
    video, asset = uuid4(), uuid4()
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    request = Request({"type": "http", "headers": [(b"range", b"bytes=1-2")]})
    async with engine.connect() as db:
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        user = dict(scope, epoch=epoch)
        await db.execute(
            t.sources.insert().values(
                **scope, id=video, title="test", kind="file", state="published"
            )
        )
        revision = t.revisions.insert().values(
            **scope,
            video_id=video,
            object_ref=key,
            object_version=version,
            duration_ms=10,
            size=size,
            content_digest="synthetic",
        )
        rev = await db.scalar(revision.values(version=1).returning(t.revisions.c.id))
        await db.execute(
            t.reviews.insert().values(
                **scope,
                revision_id=rev,
                reviewer=identity("reviewer"),
                purpose="playback",
                decision="nonpersonal",
                modality="all",
                start_ms=0,
                end_ms=10,
                epoch=epoch,
            )
        )
        await db.execute(
            t.renditions.insert().values(
                **scope,
                id=asset,
                revision_id=rev,
                object_ref=key,
                version=version,
                size=size,
                mime="video/mp4",
            )
        )
        assert (await media(asset, request, user, db)).body == b"es"
        await db.execute(revision.values(version=2))
        with pytest.raises(HTTPException) as denied:
            await media(asset, request, user, db)
        assert denied.value.status_code == 404


def test_owner_rejects_corrupt_media_and_fixture_alias(monkeypatch):
    import asyncio
    import hashlib

    from fastapi.testclient import TestClient

    from indexer.api.main import create_app
    from indexer.db.session import settings
    from tools.seed import seed

    asyncio.run(seed())
    client = TestClient(create_app(), client=("127.0.0.1", 9999))
    data = b"invalid"
    for mode, code in [("fixture", 403), ("local", 422)]:
        monkeypatch.setattr(settings, "auth_mode", mode)
        session = (
            client.post(
                "/api/v1/" + mode + "/session",
                headers={"X-Indexer": "1"},
                json={"alias": "reviewer"} if mode == "fixture" else None,
            )
            .raise_for_status()
            .json()
        )
        root = "/api/v1/libraries/" + session["memberships"][0]["id"]
        headers = {"X-CSRF": session["csrf"], "Idempotency-Key": uuid4().hex}
        uid = (
            client.post(
                root + "/uploads",
                json={
                    "size_bytes": len(data),
                    "media_kind": "media",
                    "display_name": "renamed.mp4",
                },
                headers=headers,
            )
            .raise_for_status()
            .json()["id"]
        )
        url = root + "/uploads/" + uid
        digest = hashlib.sha256(data).hexdigest()
        client.put(
            url + "/parts/0",
            content=data,
            headers={**headers, "Digest": digest, "Content-Range": "bytes 0-6/7"},
        ).raise_for_status()
        video = (
            client.post(url + "/complete", json={"digests": [digest]}, headers=headers)
            .raise_for_status()
            .json()["video_id"]
        )
        review = client.post(
            root + "/videos/" + video + "/review",
            json={"decision": "reviewed_local_nonpersonal", "expected_revision": 0},
            headers=headers,
        )
        assert review.status_code == code
        assert client.get(root + "/videos/" + video + "/playback").status_code == 404


def test_promoted_but_unregistered_upload_is_reclaimed(transfer, tmp_path, monkeypatch):
    import asyncio

    from indexer.api.routes import uploads
    from indexer.storage import discard

    _, _, send = transfer
    _, _, finish = send(b"recover")

    async def interrupted(*args, **kwargs):
        await discard.drain()
        assert len(list((tmp_path / "source").glob("*"))) == 1
        raise HTTPException(503)

    import httpx2 as httpx

    with monkeypatch.context() as scoped:
        scoped.setattr(uploads, "register_media", interrupted)
        with pytest.raises(httpx.HTTPStatusError) as exc:
            finish()
        assert exc.value.response.status_code == 503
    asyncio.run(discard.drain())
    assert not list((tmp_path / "source").glob("*"))
    assert finish()["video_id"]
    asyncio.run(discard.drain())
    assert len(list((tmp_path / "source").glob("*"))) == 1


async def test_failed_disposals_yield_to_newer_tasks(monkeypatch):
    from sqlalchemy import select

    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.storage import discard
    from tools.seed import identity, seed

    await seed()
    actor = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    keys = [f"stage/{uuid4().hex}" for _ in range(11)]
    async with engine.begin() as db:
        tasks = [await discard.queue(db, actor, [k]) for k in keys]
    # A transaction has one creation timestamp, so the last id is the last due task.
    last = tasks.index(max(tasks))

    def busy(batch):
        if batch != [keys[last]]:
            raise PermissionError

    monkeypatch.setattr(discard, "remove", busy)
    try:
        for _ in range(3):
            await discard.drain()
        async with engine.begin() as db:
            pending = set(
                await db.scalars(select(t.disposals.c.id).where(t.disposals.c.id.in_(tasks)))
            )
            assert pending == set(tasks) - {tasks[last]}
    finally:
        async with engine.begin() as db:
            await db.execute(t.disposals.delete().where(t.disposals.c.id.in_(tasks)))
