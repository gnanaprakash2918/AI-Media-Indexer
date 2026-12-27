async def test_review_summary_cites_distributed_current_cues_and_rechecks_policy(search_catalog):
    import pytest
    from fastapi import HTTPException
    from test_p22_relevance import publish_captions

    from indexer.api.routes.hierarchy import summary
    from indexer.db import tables as t

    db, user, _, _, videos, revisions = search_catalog
    cues = [(i * 200, i * 200 + 190, f"Part {i}") for i in range(20)]
    await publish_captions(search_catalog, cues, "en")
    result = await summary(videos[0], user, db)
    assert result["method"] == "transcript_extract"
    assert 1 < len(result["citations"]) <= 8 and result["citations"][-1]["start_ms"] >= 3400
    assert all(cue["text"] in result["summary"] for cue in result["citations"])
    assert (await summary(videos[1], user, db))["summary"] is None
    await db.execute(
        t.reviews.delete().where(
            t.reviews.c.revision_id == revisions[0], t.reviews.c.purpose == "search"
        )
    )
    with pytest.raises(HTTPException) as denied:
        await summary(videos[0], user, db)
    assert denied.value.status_code == 404
