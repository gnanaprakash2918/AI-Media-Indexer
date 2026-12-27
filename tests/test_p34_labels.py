from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.routes import evaluations, feedback, saved
from indexer.db import tables as t


async def test_evaluation_promotion_is_private_and_rechecks_playback(search_catalog):
    db, user, _, _, videos, revisions = search_catalog
    body = evaluations.Label(
        query_text="synthetic review", video_id=videos[0], start_ms=10, end_ms=130
    )
    item = await evaluations.promote(body, user, db)
    assert (await evaluations.labels(user, db))["items"] == [item]
    assert not (await saved.saved(user, db))["items"]
    assert not (await evaluations.labels(user | {"principal_id": uuid4()}, db))["items"]
    raw = await db.scalar(
        select(t.saved_queries.c.encrypted_definition_ref).where(t.saved_queries.c.id == item["id"])
    )
    assert body.query_text not in raw and str(videos[0]) not in raw
    with pytest.raises(HTTPException):
        await evaluations.promote(body.model_copy(update={"end_ms": 4001}), user, db)
    await db.execute(
        t.reviews.delete().where(
            t.reviews.c.revision_id == revisions[0], t.reviews.c.purpose == "playback"
        )
    )
    assert not (await evaluations.labels(user, db))["items"]
    with pytest.raises(HTTPException):
        await evaluations.promote(body, user, db)
    assert (await evaluations.remove_label(item["id"], user, db)).status_code == 204


async def test_private_pruning_preserves_recent_examples_saved_searches_and_other_owners(
    search_catalog,
):
    from datetime import UTC, datetime, timedelta

    db, user, _, _, videos, _ = search_catalog
    example = evaluations.Label(query_text="example", video_id=videos[0], start_ms=10, end_ms=30)
    expired = await evaluations.promote(example, user, db)
    recent = await evaluations.promote(example, user, db)
    other = user | {"principal_id": uuid4()}
    theirs = await evaluations.promote(example, other, db)
    definition = await saved.save(saved.Definition(query="train"), user, db)
    vote = feedback.Vote(video_id=videos[0], at_ms=10, channel="combined", outcome="useful")
    key = uuid4()
    totals = await feedback.feedback(vote, key, user, db)
    assert totals["combined"] == {"useful": 1, "miss": 0}
    assert await feedback.feedback(vote, key, user, db) == totals
    assert (await feedback.totals(other, db))["combined"]["useful"] == 0
    q = t.saved_queries.c
    await db.execute(
        t.saved_queries.update()
        .where(q.id != recent["id"], q.library_id == user["library_id"])
        .values(created_at=datetime.now(UTC) - timedelta(days=90))
    )
    assert await evaluations.prune_labels(30, "delete_my_older_labels", user, db) == {"removed": 1}
    assert await evaluations.prune_labels(30, "delete_my_older_labels", user, db) == {"removed": 0}
    assert await db.scalar(select(q.id).where(q.id == expired["id"])) is None
    assert (await evaluations.labels(user, db))["items"] == [recent]
    assert (await evaluations.labels(other, db))["items"] == [theirs]
    assert (await saved.saved(user, db))["items"][0]["id"] == definition["id"]
    assert await feedback.totals(user, db) == totals


async def test_pruning_requires_local_reviewer_age_confirmation_and_csrf(
    search_catalog, monkeypatch
):
    import httpx

    from indexer.api.deps import transaction
    from indexer.api.main import create_app
    from tools.seed import seed

    await seed()
    db, user, *_ = search_catalog
    api = create_app()

    async def isolated():
        yield db

    api.dependency_overrides[transaction] = isolated
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://127.0.0.1/api/v1/"
    ) as client:
        login = (
            (await client.post("local/session", headers={"X-Indexer": "1"}))
            .raise_for_status()
            .json()
        )
        url = f"libraries/{user['library_id']}/eval-queries"
        params = {"older_than_days": 30, "confirm": "delete_my_older_labels"}
        assert (await client.delete(url, params=params)).status_code == 403
        client.headers["X-CSRF"] = login["csrf"]
        assert (await client.delete(url, params=params)).status_code == 404
        library = (
            (await client.post("libraries", json={"name": uuid4().hex})).raise_for_status().json()
        )
        url = f"libraries/{library['id']}/eval-queries"
        for invalid in (
            {"older_than_days": 30},
            params | {"confirm": "yes"},
            params | {"older_than_days": 0},
        ):
            assert (await client.delete(url, params=invalid)).status_code == 422
        assert (await client.delete(url, params=params)).status_code == 200
        monkeypatch.setattr(evaluations.settings, "auth_mode", "fixture")
        with pytest.raises(HTTPException) as denied:
            await evaluations.prune_labels(30, "delete_my_older_labels", user, db)
        assert denied.value.status_code == 404
