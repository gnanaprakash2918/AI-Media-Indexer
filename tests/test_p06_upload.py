from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes.uploads import byte_range
from indexer.media.probe import probe
from tools.make_fixture import make

pytestmark = pytest.mark.usefixtures("fixture_accounts")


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
