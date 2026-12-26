from indexer.graph.walk import mentions, walk


def test_links():
    text = "மீரா and Mira, Mira"
    matches = list(mentions(text, {"மீரா", "Mira"}))
    assert len(matches) == 3 and all(text[a:b] == s for a, b, s in matches)
    edges = {"A": [("B", "r1")], "B": [("A", "r1"), ("C", "r2")]}
    assert walk("A", edges, {"r1", "r2"})[0] == ["A", "B", "C"]
    assert walk("A", edges, {"r1"})[0] == ["A", "B"]


async def test_graph_limits_only_authorized_captions(search_catalog):
    from datetime import timedelta

    from sqlalchemy import event, func
    from test_p22_relevance import publish_captions

    from indexer.api.routes.review import evidence
    from indexer.db import tables as t

    db, user, scope, generation, videos, revisions = search_catalog
    await publish_captions(
        search_catalog, [(i * 20, i * 20 + 19, "recent") for i in range(130)], "en"
    )
    [older] = await publish_captions(
        (db, user, scope, generation, videos[1:], revisions[1:]), [(0, 20, "older")], "en"
    )
    await db.execute(
        t.sources.update()
        .where(t.sources.c.id == videos[1])
        .values(created_at=func.now() - timedelta(days=1))
    )
    statements = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: statements.append(1))
    page = await evidence(None, user, db)
    assert page["limited"] and len(page["items"]) == 100
    first = len(statements)
    await db.execute(
        t.reviews.update().where(t.reviews.c.revision_id == revisions[0]).values(epoch=1)
    )
    statements.clear()
    page = await evidence(None, user, db)
    assert not page["limited"] and [item["id"] for item in page["items"]] == [older]
    assert first < 30 and len(statements) < 30
