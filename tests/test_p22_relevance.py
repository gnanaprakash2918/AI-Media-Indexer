"""Fixed search challenges. Measure rank by the cited observation, never by its wording."""

from uuid import uuid4

import numpy as np
import pytest

from indexer.api.routes import search, similar
from indexer.db import tables as t
from indexer.providers.prompts.scene_v1 import Intent
from indexer.search import explain, rerank
from indexer.search.fuse import vote_weight
from indexer.search.intent import media_intent
from indexer.search.moments import combine
from indexer.worker.stages import index

# Each tuple has a request, an earlier distractor and the preferred current caption.
CASES = (
    ("art", "Put it in the cart", "Modern art is upstairs"),
    ("car", "A carpet is arriving", "Where is the car?"),
    ("flight 12", "Flight 120 is delayed", "Board flight 12 here"),
    ("gate B-17", "Gate B-170", "Go to gate B-17"),
    ("green tea", "Tea comes in a green box", "We serve green tea"),
    ("credit card", "The card is out of credit", "Insert the credit card here"),
    ("red fox", "The fox chased a red balloon", "A red, fox-shaped kite"),
    ("station 4", "Station 43", "The next stop is station 4"),
    ("C++", "See section C", "C++ workshop"),
    ("résumé", "Please resume", "Send your re\u0301sume\u0301"),
    ("CAFÉ", "Caféteria", "At the cafe\u0301 today"),
    ("ＡＢＣ ４２", "ABC 421", "Read ABC 42"),
    ("When did someone say சென்னை ４２?", "சென்னை 420", "சென்னை 42"),
    ("When is محطة القطار mentioned?", "القطار في محطة كبيرة", "محطة القطار"),
    ("Where do they mention meeting room nine?", "Room nine has a meeting", "Meeting room nine"),
    ("talking about New York", "York has a new building", "New York is busy"),
    ("Where does the speaker discuss bicycles?", "Motorcycles", "We rent bicycles"),
    ("copper wire", "copper cable", "Spools of copper wire"),
    ("東京", "大阪", "東京都"),
    ("ocean", "a lake", "Ocean waves"),
    ('"Light 100%_done"', "Light 100xAdone", "Light 100%_done"),
    ('"Open Sesame"', "open sesame", "Open Sesame"),
)


def test_incidental_fragment_cannot_cancel_a_stronger_semantic_caption_vote():
    signals = {
        "keyword": {"score": 0.25, "weight": 0.25, "rank": 1},
        "transcript": {"score": 0.8, "rank": 2},
    }
    assert vote_weight(signals, "keyword") == 0
    assert vote_weight(signals, "transcript") == 1
    signals["transcript"]["rank"] = 300
    assert vote_weight(signals, "keyword") == 0.25
    assert vote_weight(signals, "transcript") == 0


@pytest.fixture
async def catalog(search_catalog):
    return await add_cases(search_catalog, CASES)


async def publish_captions(search_catalog, rows, language):
    db, _, scope, generation, _, revisions = search_catalog
    source = dict(scope, revision_id=revisions[0])
    stream, partition = uuid4(), uuid4()
    await db.execute(
        t.streams.insert().values(
            **source, id=stream, kind="subtitle", codec="srt", tb_num=1, tb_den=1000, details={}
        )
    )
    await db.execute(
        t.partitions.insert().values(
            **source,
            **index.span(0, 4000),
            id=partition,
            channel="subtitle",
            digest="fixture",
            clock_ref=stream,
        )
    )
    await db.execute(
        t.publications.insert().values(
            **scope, generation_id=generation, partition_id=partition, checks={}
        )
    )
    return await index.save_cues(db, source, rows, partition, stream, "srt", language, True)


async def add_cases(search_catalog, cases):
    db, user, scope, _, videos, _ = search_catalog
    # Both the SQL authorization page and neural shortlist end before the best hit.
    texts = [bad for _, bad, _ in cases] + ["garden with a blue fountain"] * 135
    texts.extend(good for _, _, good in cases)
    texts += ["the garden fountain", "retired name"]
    rows = [(i * 20, i * 20 + 18, text) for i, text in enumerate(texts)]
    ids = await publish_captions(search_catalog, rows, "und")
    await db.execute(
        t.corrections.insert().values(
            **scope,
            target_ref=ids[-1],
            expected_revision=0,
            new_revision=1,
            action="subtitle",
            patch={"text": "Restored title"},
            actor=user["principal_id"],
            reason_code="fixture",
            idempotency_key=uuid4().hex,
        )
    )
    return db, user, videos[0], ids


async def lookup(catalog, query, **kwargs):
    db, user, video, _ = catalog
    body = search.Search(
        query=query, filters=search.Filters(video_ids=(video,), channels=("subtitle",)), **kwargs
    )
    result = await search.search(body, user, db)
    assert [r["id"] for r in result["items"]] == [c["id"] for c in result["citations"]]
    return result


async def caption_ranks(catalog, cases):
    preferred = catalog[-1][-len(cases) - 2 : -2]
    ranks = []
    neural = 0
    for (query, _, _), expected in zip(cases, preferred, strict=True):
        result = await lookup(catalog, query, limit=5)
        ids = [r["id"] for r in result["items"]]
        ranks.append(ids.index(expected) + 1 if expected in ids else 0)
        neural += any(
            row["explanation"].get("rerank", {}).get("method") == "minilm"
            for row in result["items"]
        )
    return ranks, neural


async def test_first_caption_relevance(catalog, monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: False)
    ranks, neural = await caption_ranks(catalog, CASES)
    print("Caption ranks at five", ranks)
    assert neural == 0
    assert ranks == [1] * len(CASES)


async def test_best_caption_survives_both_cutoffs_and_current_edit_checks(catalog, monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: False)
    for mode, rescore in (("fast", False), ("fast", True), ("exhaustive", True)):
        result = await lookup(catalog, "garden fountain", mode=mode, limit=1, rerank=rescore)
        assert result["items"][0]["id"] == catalog[-1][-2]
        assert result["state"] == "partial"
        if mode == "exhaustive":
            assert result["coverage"]["matching_cues"] == 136
    assert (await lookup(catalog, "restored title"))["items"][0]["edited"]
    for negative in ("retired name", '"the café today"', '"ABC ４２"', "no such result"):
        assert not (await lookup(catalog, negative))["items"]
    db, user, _, _ = catalog
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.library_id == user["library_id"], t.reviews.c.purpose == "search")
        .values(decision="unavailable")
    )
    assert not (await lookup(catalog, "garden fountain"))["items"]


async def test_small_page_does_not_remove_keyword_evidence_from_a_later_frame(
    catalog, search_catalog, monkeypatch
):
    db, user, video, ids = catalog
    _, _, scope, _, _, revisions = search_catalog
    # One measured frame falls in the 41st of many equally good captions.
    index_at = len(CASES) + 40
    vector = np.eye(1, 768, dtype="<f4")[0]
    monkeypatch.setattr(similar, "enabled", lambda channel="image": channel == "image")
    monkeypatch.setattr(similar, "image_space", lambda: "fixture")

    async def question(_):
        return vector

    monkeypatch.setattr(similar, "question_vector", question)
    await db.execute(
        t.frame_batches.insert().values(
            **scope,
            revision_id=revisions[0],
            ordinal=0,
            space="fixture",
            times_ms=[index_at * 20],
            embeddings=vector.tobytes(),
        )
    )
    body = search.Search(
        query="garden", filters=search.Filters(video_ids=(video,)), limit=1, rerank=False
    )
    result = await search.search(body, user, db)
    assert len(result["items"]) == len(result["citations"]) == 1
    assert result["items"][0]["id"] == result["citations"][0]["id"]
    assert result["state"] == "partial"
    (hit,) = result["retrieval"]["items"]
    assert hit["cue_id"] == str(ids[index_at])
    assert set(hit["matches"]) == {"keyword", "frame"}


async def test_neural_tie_break_uses_lexical_grade_and_keeps_fragments_weak(catalog, monkeypatch):
    async def predictions(query, rows, language):
        return {i: 3.0 if row["excerpt"].startswith("Tea") else 2.0 for i, row in enumerate(rows)}

    monkeypatch.setattr(rerank, "cross_scores", predictions)
    result = await lookup(catalog, "green tea", limit=1)
    assert result["items"][0]["excerpt"] == "We serve green tea"
    result = await lookup(catalog, "flight 12")
    assert [row["explanation"]["confidence"] for row in result["items"]] == [2, 1]


@pytest.mark.parametrize(
    "query", ["a green bicycle", "riding a bicycle", "a cyclist rides a bicycle"]
)
async def test_visual_details_beat_a_class_label_and_incidental_words(monkeypatch, query):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: False)
    plan = media_intent(query, Intent(kind="appearance", visual=query))
    event = {
        "video_id": "other",
        "kind": "object",
        "start_ms": 0,
        "end_ms": 500,
        "label": "bicycle",
        "fragment_id": "b",
        "confidence": 0.99,
    }
    literal = {"video_id": "spoken", "start_ms": 0, "end_ms": 500, "score": 1, "excerpt": query}
    sources = [
        ("other", "Parked bike", 1000, [], [(100, 0.04)], []),
        ("spoken", "Mention", 1000, [], [], []),
        ("image", "Scene", 1000, [], [(100, 0.31)], []),
    ]
    rows = combine(
        sources, events=[event], literal=[literal], focus=plan.focus, weights=plan.channel_weights()
    )
    for hit in rows:
        hit["explanation"] = explain.combined(hit)
    ranked = await rerank.rerank(plan.speech, rows, limit=1)
    assert ranked[0]["video_id"] == "image"
    assert all(row["explanation"]["confidence"] == 1 for row in ranked)
