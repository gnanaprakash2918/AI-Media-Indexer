"""End-to-end retrieval and ranking regressions on a rolled-back approved catalog."""

from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from test_p22_relevance import publish_captions

from indexer.api.routes import agent, search, search_contracts, similar
from indexer.db import tables as t
from indexer.search import explain, rerank


@pytest.fixture
async def flat_scene(search_catalog, monkeypatch):
    import numpy as np

    from indexer.worker.stages import vision

    db, user, _, _, videos, revisions = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda channel="image": channel == "image")
    monkeypatch.setattr(similar, "image_space", lambda: "fixture")
    query = np.eye(1, 768, dtype="<f4")[0]
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value=query))
    ticks = [100 * i for i in range(36)]
    matrix = np.zeros((36, 768), dtype="<f4")
    matrix[:, 0] = [0.30 - i * 0.0001 for i in range(34)] + [0, -0.1]
    matrix[:, 1] = np.sqrt(1 - matrix[:, 0] ** 2)
    batches = [(ticks[i : i + 12], matrix[i : i + 12].tobytes()) for i in range(0, 36, 12)]
    await vision.save(db, user, batches, space="fixture", revision_id=revisions[0])
    return db, user, videos[0], ticks


async def test_individual_mode_exposes_every_scored_tick_in_both_searches(flat_scene):
    db, user, video, ticks = flat_scene
    body = search.Search(
        query="cup",
        limit=3,
        rerank=False,
        filters=search.Filters(channels=("frame",), video_ids=(video,)),
    )
    normal = await search.search(body, user, db)
    assert len(normal["retrieval"]["visual"]["items"]) == 1
    expanded = body.model_copy(update={"individual_frames": True})
    first = await search.search(expanded, user, db)
    assert first["next_cursor"]
    tail = await search.search(
        expanded.model_copy(update={"cursor": first["next_cursor"], "bulk": True}), user, db
    )
    assert not tail["next_cursor"]
    rows = [h for page in (first, tail) for h in page["retrieval"]["visual"]["items"]]
    assert [h["start_ms"] for h in rows] == ticks
    assert [h["explanation"]["confidence"] for h in rows[-2:]] == [0, 0]
    assert first["retrieval"]["items"] == normal["retrieval"]["items"]
    scan = similar.FrameScan(query="cup", video_id=video, individual_frames=True)
    start = await similar.find_frames(scan, user, db)
    assert start["next_cursor"] and len(start["items"]) == similar.VISUAL_LIMIT
    rest = scan.model_copy(update={"cursor": start["next_cursor"], "bulk": True})
    end = await similar.find_frames(rest, user, db)
    assert not end["next_cursor"] and start["items"] + end["items"] == rows
    for update in ({"individual_frames": False}, {"query": "different"}):
        with pytest.raises(HTTPException) as err:
            await similar.find_frames(rest.model_copy(update=update), user, db)
        assert err.value.status_code == 409


async def test_late_quoted_caption_is_considered_before_the_first_page(flat_scene, search_catalog):
    db, user, video, _ = flat_scene
    await publish_captions(search_catalog, [(10, 30, "cup"), (1000, 1350, "cup")], "en")
    body = search.Search(
        query='"cup"', limit=1, rerank=False, filters=search.Filters(video_ids=(video,))
    )
    first = await search.search(body, user, db)
    bigger = await search.search(body.model_copy(update={"limit": 10}), user, db)
    assert first["retrieval"]["items"] == bigger["retrieval"]["items"][:1]
    remaining = await search.search(
        body.model_copy(update={"cursor": first["next_cursor"], "bulk": True}), user, db
    )
    assert (
        first["retrieval"]["items"] + remaining["retrieval"]["items"]
        == bigger["retrieval"]["items"]
    )


async def test_missing_vectors_budget_counts_distinct_inputs_not_occurrences(
    search_catalog, monkeypatch
):
    import numpy as np

    db, user, _, generation, _, revisions = search_catalog
    lines = ["repeated"] * 140 + ["late arrival", "repeated"]
    ids = await publish_captions(
        search_catalog, [(i * 20, i * 20 + 19, line) for i, line in enumerate(lines)], "en"
    )
    vector = np.eye(1, 1024, dtype="<f4")[0]
    missing = set()

    async def encode(texts, check):
        assert texts == ["repeated", "late arrival"]
        return [(-vector).tobytes(), vector.tobytes()]

    monkeypatch.setattr(similar.captions, "encode", encode)
    _, scores = await similar.score_cues(
        db, user, [revisions[0]], generation, "en", vector, None, missing
    )
    assert not missing
    assert [item[2] for item in scores[revisions[0]]] == ids
    assert max(scores[revisions[0]], key=lambda row: row[1])[2] == ids[-2]


async def test_same_caption_does_not_disqualify_later_stronger_frame(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: False)
    rows = [semantic(i, "Background chatter", 0.1) for i in range(1, 102)]
    for i, row in enumerate(rows):
        row["matches"]["frame"] = {
            "at": i,
            "rank": 1 if i == 100 else i + 2,
            "score": 0.92 if i == 100 else 0.09,
        }
        row["explanation"] = explain.combined(row)
    ranked = await rerank.rerank("holding a cup", rows)
    assert ranked[0]["id"] == "101"
    assert len({h["id"] for h in ranked}) == 101


async def test_distinct_event_samples_survive_fast_and_frame_paging(search_catalog, monkeypatch):
    import numpy as np

    from indexer.media.boundaries import hierarchy
    from indexer.worker.stages import vision

    db, user, scope, _, videos, revisions = search_catalog
    monkeypatch.setattr(similar.settings, "hybrid_retrieval", True)
    monkeypatch.setattr(similar, "enabled", lambda channel="image": channel == "image")
    monkeypatch.setattr(similar, "image_space", lambda: "fixture")
    query = np.eye(1, 768, dtype="<f4")[0]
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value=query))
    ticks = [(20 + 100 * i, 0.30 - i * 0.0001) for i in range(36)]
    matrix = np.eye(36, 768, k=1, dtype="<f4")
    matrix[:, 0] = [score for _, score in ticks]
    matrix[:, 1:] *= np.sqrt(1 - matrix[:, :1] ** 2)
    batches = [
        ([ms for ms, _ in ticks[i : i + 12]], matrix[i : i + 12].tobytes())
        for i in range(0, 36, 12)
    ]
    await vision.save(db, user, batches, space="fixture", revision_id=revisions[0])
    outline = hierarchy(revisions[0], 4000, batches, [], "fixture")
    await db.execute(t.segments.insert(), [scope | part for part in outline])
    body = search.Search(
        query="cup",
        limit=9,
        rerank=False,
        filters=search.Filters(channels=("frame",), video_ids=(videos[0],)),
    )
    seen = []
    for _ in range(5):
        result = await search.search(body, user, db)
        fused = result["retrieval"]["items"]
        frames = result["retrieval"]["visual"]["items"]
        assert [h["start_ms"] for h in fused] == [h["start_ms"] for h in frames]
        seen.extend(h["start_ms"] for h in frames)
        if not result["next_cursor"]:
            break
        body = body.model_copy(update={"cursor": result["next_cursor"]})
    assert seen == [ms for ms, _ in ticks]
    one = similar.FrameQuery(query="cup", video_id=videos[0])
    first = await similar.find_frames(one, user, db)
    second = await similar.find_frames(
        one.model_copy(update={"cursor": first["next_cursor"]}), user, db
    )
    assert not second["next_cursor"]
    assert [h["start_ms"] for h in first["items"] + second["items"]] == seen


@pytest.fixture
async def series(search_catalog, monkeypatch):
    db, user, scope, _, videos, _ = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda *args: False)
    monkeypatch.setattr(rerank.local, "enabled", lambda *args: False)
    ids = await publish_captions(
        search_catalog, [(i * 20, i * 20 + 19, f"Lantern stop {i}") for i in range(137)], "en"
    )
    return db, user, scope, videos[0], ids


@pytest.mark.parametrize(
    "mode,channels,query",
    [
        ("fast", ("subtitle",), "lantern"),
        ("exhaustive", ("subtitle",), "lantern"),
        ("fast", (), "lantern"),
        ("fast", (), '"Lantern"'),
        ("fast", (), "Where is the lantern?"),
    ],
)
async def test_every_scoped_occurrence_is_reachable(series, mode, channels, query):
    db, user, _, video, ids = series
    body = search.Search(
        query=query,
        limit=19,
        mode=mode,
        filters=search.Filters(channels=channels, video_ids=(video,)),
    )
    direct, fused, scores = [], [], []
    for _ in range(9):
        page = await search.search(body, user, db)
        assert len(page["items"]) <= 19
        assert [h["id"] for h in page["items"]] == [c["id"] for c in page["citations"]]
        direct.extend(h["id"] for h in page["items"])
        ranked = page.get("retrieval", {}).get("items", [])
        assert len(ranked) <= 19
        fused.extend(h["cue_id"] for h in ranked)
        scores.extend(h["explanation"].get("match_score") for h in page["items"] + ranked)
        if not page.get("next_cursor"):
            break
        body = body.model_copy(update={"cursor": page["next_cursor"]})
    print(mode, query, channels, len(direct), len(fused))
    assert not page.get("next_cursor")
    if not query.endswith("?"):
        assert direct == ids
    if not channels and not query.startswith('"'):
        assert len(fused) == len(set(fused)) == len(ids)
        assert set(fused) == set(map(str, ids))
    assert scores and all(0 < s <= 1 for s in scores)


async def test_cursor_is_bound_to_scope_order_and_current_evidence(series):
    db, user, scope, video, ids = series
    body = search.Search(
        query="lantern", limit=4, filters=search.Filters(video_ids=(video,), channels=("subtitle",))
    )
    first = await search.search(body, user, db)
    cursor = first["next_cursor"]
    assert cursor
    more = body.model_copy(update={"cursor": cursor})
    for other in (
        more.model_copy(update={"query": "Lantern"}),
        more.model_copy(update={"limit": 5}),
        more.model_copy(update={"filters": search.Filters(channels=("subtitle",))}),
    ):
        with pytest.raises(HTTPException) as exc:
            await search.search(other, user, db)
        assert exc.value.status_code == 409
    await db.execute(
        t.corrections.insert().values(
            **scope,
            target_ref=ids[0],
            expected_revision=0,
            new_revision=1,
            action="subtitle",
            patch={"text": "Another lantern"},
            actor=user["principal_id"],
            reason_code="fixture",
            idempotency_key="edit",
        )
    )
    with pytest.raises(HTTPException) as exc:
        await search.search(more, user, db)
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        await search.search(more.model_copy(update={"bulk": True}), user, db)
    assert exc.value.status_code == 409


def semantic(index, text, score=0.6):
    hit = {
        "id": str(index),
        "excerpt": text,
        "rank_score": 1 / (60 + index),
        "matches": {"transcript": {"score": score, "at": index, "rank": index}},
    }
    return dict(hit, explanation=explain.combined(hit))


@pytest.mark.parametrize(
    "query,decoy,good",
    [
        ("Where is bus 17?", "Bus 170 is at gate six.", "Bus 17 stops at the plaza."),
        ("red bicycle", "He bought a bicycle helmet and a red scarf.", "I saw the red bicycle."),
        ("Where is flight AX42?", "Flight AX24 is in terminal 3.", "AX42 is in terminal 2."),
        ("பால்", "பல்", "பால்"),
        ("C++ course", "Take a C course.", "Here is the C++ course."),
    ],
)
async def test_distinct_strong_caption_beyond_model_window(monkeypatch, query, decoy, good):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: True)
    predict = AsyncMock(side_effect=lambda req, times: [1.0] * len(times))
    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [semantic(i, decoy) for i in range(1, 101)] + [semantic(101, good)]
    hits = await rerank.rerank(query, rows)
    print(ascii(query), next(i for i, row in enumerate(hits, 1) if row["id"] == "101"))
    assert len(hits) == 101 and hits[0]["id"] == "101"
    assert hits[0]["explanation"]["rerank"]["prior"] == 101
    if predict.await_count:
        passages = predict.await_args.args[0]["passages"]
        assert good in passages and len(passages) <= 20


async def test_weak_singleton_is_not_assigned_high_confidence(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: False)
    values = []
    for score in (0.001, 0.88):
        (row,) = await rerank.rerank("harbor", [semantic(1, "unrelated", score)])
        values.append(row["explanation"]["rerank"]["score"])
    assert values[1] > values[0] + 0.3


@pytest.mark.parametrize("cited", [True, False])
async def test_accurate_preserves_uncited_text_separately(monkeypatch, series, cited):
    db, user, _, video, _ = series
    items = [
        {
            "video_id": video,
            "channel": "subtitle",
            "title": "Trip",
            "excerpt": f"Lantern {i}",
            "reference": i,
            "start_ms": i,
            "end_ms": i + 1,
            "explanation": explain.direct("terms"),
        }
        for i in range(1, 4)
    ]
    answer = {"kind": "extract", "text": "Lantern 2", "citation": 2} if cited else None
    mock = AsyncMock(
        return_value={
            "items": items,
            "answer": answer,
            "strategy": "caption",
            "state": "grounded" if cited else "insufficient",
            "limitations": [],
            "steps": [{"tool": "verify", "count": 3}],
        }
    )
    monkeypatch.setattr(agent, "ask", mock)
    page = await search.search(
        search.Search(query="When is the lantern?", mode="accurate"), user, db
    )
    result = page["agent"]
    assert [hit["excerpt"] for hit in result["items"]] == (["Lantern 2"] if cited else [])
    assert {hit["excerpt"] for hit in result["alternatives"]} == (
        {"Lantern 1", "Lantern 3"} if cited else {"Lantern 1", "Lantern 2", "Lantern 3"}
    )
    all_rows = result["items"] + result["alternatives"]
    assert [hit["reference"] for hit in all_rows] == [1, 2, 3]
    assert all("match_score" in h["explanation"] for h in all_rows)
    assert not result["answer"] or result["answer"]["citation"] == 1


async def test_frames_beyond_twenty_four_are_pageable(search_catalog, monkeypatch):
    db, user, _, _, videos, _revisions = search_catalog
    monkeypatch.setattr(similar, "enabled", lambda channel="image": channel == "image")
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="q"))

    async def batch(db, user, ids, visual):
        return {revision: [(500, 0.43)] for revision in ids}

    monkeypatch.setattr(similar, "visual_batch", batch)
    body = search.Search(
        query="blue square",
        limit=18,
        rerank=False,
        filters=search.Filters(channels=("frame",), video_ids=tuple(videos[:35])),
    )
    page = await search.search(body, user, db)
    assert page["next_cursor"]
    tail = await search.search(body.model_copy(update={"cursor": page["next_cursor"]}), user, db)
    assert not tail["next_cursor"]
    for key in ("visual", "items"):
        groups = [response["retrieval"] for response in (page, tail)]
        rows = [
            r for group in groups for r in (group[key]["items"] if key == "visual" else group[key])
        ]
        assert len(rows) == len({h["video_id"] for h in rows}) == 35

    async def scored(*args):
        from types import SimpleNamespace

        for video in videos[:35]:
            yield (
                SimpleNamespace(video=video, title="Demo", duration_ms=10000),
                [(500, 0.43)],
                [],
                [],
            )

    monkeypatch.setattr(similar, "scored_sources", scored)
    first = await similar.find_frames(similar.FrameQuery(query="blue"), user, db)
    assert len(first["items"]) == 24 and first["next_cursor"]
    second = await similar.find_frames(
        similar.FrameQuery(query="blue", cursor=first["next_cursor"]), user, db
    )
    assert not second["next_cursor"]
    frames = first["items"] + second["items"]
    assert len(frames) == len({h["video_id"] for h in frames}) == 35
    assert all(h["explanation"]["match_score"] == 0.43 for h in frames)


@pytest.mark.parametrize("count", [20, 200, 1000])
def test_bulk_continuations_bound_prefix_visits(count):
    visits = 0

    class Counted(list):
        def __iter__(self):
            nonlocal visits
            for row in super().__iter__():
                visits += 1
                yield row

    body = search.Search(query="lantern", bulk=True)
    seen = []
    while True:
        start = search.pages.offset(body)
        end = min(count, start + search.pages.width(body, start))
        result = {
            "items": Counted({"id": i} for i in range(end)),
            "citations": [],
            "coverage": {"more_cues": end < count},
        }
        search.pages.page(body, {}, result, start)
        seen.extend(row["id"] for row in result["items"][:])
        if not result["next_cursor"]:
            break
        body = body.model_copy(update={"cursor": result["next_cursor"]})
    assert seen == list(range(count))
    assert visits <= 2 * count


async def test_bulk_continuation_preserves_ordinary_cursor_and_citations(series):
    db, user, _, video, ids = series
    request = search.Search(
        query="lantern",
        limit=19,
        filters=search.Filters(video_ids=(video,), channels=("subtitle",)),
    )
    first = await search.search(request, user, db)
    rest = await search.search(
        request.model_copy(update={"cursor": first["next_cursor"], "bulk": True}), user, db
    )
    assert not rest["next_cursor"]
    for key in ("items", "citations"):
        assert [row["id"] for row in first[key] + rest[key]] == ids


@pytest.mark.parametrize("size", [1, 32, 128])
async def test_compound_alignment_one_statement_per_batch(search_catalog, size):
    from types import SimpleNamespace

    from sqlalchemy import event

    from indexer.api.routes import compound

    db, user, _, generation, _, revisions = search_catalog
    statements = []

    def count(*args):
        statements.append(args[2])

    event.listen(db.sync_connection, "before_cursor_execute", count)
    try:
        plan = SimpleNamespace(voice="River", face="Sam", topic="lantern")
        assert not await compound.aligned(db, user, tuple(revisions[:size]), generation, plan, None)
        assert len(statements) == 1
    finally:
        event.remove(db.sync_connection, "before_cursor_execute", count)


async def test_generated_search_and_catalog_contracts(series):
    import json

    from fastapi.encoders import jsonable_encoder
    from pydantic import TypeAdapter

    db, user, _, video, _ = series
    for view in ("names", "summary", "full"):
        data = await search.videos(user, db, view=view)
        assert len(data["items"]) > 100
        assert search.CatalogPage.model_validate(data).model_dump(mode="json") == jsonable_encoder(
            data
        )
    request = search.Search(
        query="lantern", filters=search.Filters(video_ids=(video,), channels=("subtitle",))
    )
    result = await search.search(request, user, db)
    assert search.SearchResult.model_validate(result).model_dump(
        mode="json", exclude_unset=True
    ) == jsonable_encoder(result)
    for timing in ({"timing": "estimated"}, {}):
        citation = result["citations"][0] | {"uncertainty_ms": timing}
        assert (
            search_contracts.CaptionCitation.model_validate(citation).model_dump()["uncertainty_ms"]
            == timing
        )
    response = await search.search(request, user, db, "text/event-stream")
    events = []
    async for chunk in response.body_iterator:
        kind, data = chunk.strip().split("\n")
        wire = {
            "event": kind.removeprefix("event: "),
            "data": json.loads(data.removeprefix("data: ")),
        }
        TypeAdapter(search_contracts.SearchEvent).validate_python(wire)
        events.append(wire)
    assert events[-1]["event"] == "result"
    for key in ("items", "citations", "next_cursor"):
        assert events[-1]["data"][key] == jsonable_encoder(result[key])
