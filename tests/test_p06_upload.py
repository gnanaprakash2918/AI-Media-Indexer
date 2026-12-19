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
    upload = client.post(
        root,
        json={"size_bytes": 6, "media_kind": "media", "display_name": "sample"},
        headers=headers,
    ).json()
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
    reopened = TestClient(create_app(), cookies=client.cookies)
    assert reopened.get(url).json()["received_parts"] == {"0": hashlib.sha256(b"abc").hexdigest()}
    assert put(reopened, 0, b"xxx").status_code == 409
    assert put(reopened, 1, b"def").status_code == 200
    assert reopened.delete(url, headers=headers).status_code == 204
    assert put(client, 0, b"abc").status_code == 409
