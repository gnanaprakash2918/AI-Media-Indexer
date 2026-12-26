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
    definition = {
        "query": "a synthetic phrase",
        "language": "und",
        "mode": "fast",
        "rerank": False,
        "video_id": "00000000-0000-0000-0000-000000000012",
        "transcript_only": True,
    }
    assert client.post(url, json=definition).status_code == 403
    entry = client.post(url, json=definition, headers=headers).json()
    assert entry["rerank"] is False
    assert entry["video_id"] == definition["video_id"] and entry["transcript_only"]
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


async def test_overlap_clips_use_cue_and_sample_only(monkeypatch):
    from indexer.api.routes import tracks

    seen = []

    async def lookup(db, user, kind, **options):
        assert options["spans"] == {"movie": [(10, 60), (4100, 4101)]}
        assert options["language"] == "ta"
        seen.append(kind)
        return {"items": [{"kind": kind}], "more": kind == "voice"}

    monkeypatch.setattr(tracks, "matches", lookup)
    result = {
        "items": [{"video_id": "movie", "start_ms": 10, "end_ms": 60}],
        "retrieval": {
            "visual": {
                "items": [
                    {"video_id": "movie", "start_ms": 4100, "clip_start_ms": 2100, "end_ms": 8100}
                ]
            }
        },
    }
    await tracks.overlap_clips(None, {}, result, "ta")
    assert seen == ["face", "voice", "mask"]
    assert result["overlap_clips"] == {
        "items": [{"kind": "face"}, {"kind": "voice"}, {"kind": "mask"}],
        "more": True,
    }
    seen.clear()
    await tracks.overlap_clips(None, {}, {"items": []}, "ta")
    assert not seen


def test_named_mask_uses_label_instead_of_captions():
    from indexer.api.routes.tracks import track_query

    assert track_query('object named "Camera 2"') == ("mask", "Camera 2", "")
    assert track_query("show masks named लाल") == ("mask", "लाल", "")
    assert track_query("objects with camera") == ("mask", None, "camera")
    assert track_query('mask named ""') is None
    assert track_query("object on a desk") is None
