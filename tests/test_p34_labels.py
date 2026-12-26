from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from indexer.api.routes import evaluations, saved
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
