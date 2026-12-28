"""Opt-in GPU comparison. Run explicitly on a local migrated fixture with installed weights."""

import base64

import pytest
from test_p22_relevance import CASES, add_cases, caption_ranks, publish_captions

from eval.hybrid import write_control
from indexer.api.routes import search
from indexer.db import tables as t
from indexer.db.session import engine, settings
from indexer.providers import local
from indexer.worker.stages import text, vision
from tools.clip_bench import controls


@pytest.fixture(autouse=True)
async def local_only():
    assert settings.profile == "fixture" and engine.url.host in ("localhost", "127.0.0.1", "::1")
    assert local.enabled("reranker"), "Enable local retrieval and install the approved reranker"
    try:
        yield
    finally:
        await local.shutdown()


async def test_installed_caption_reranker(search_catalog):
    catalog = await add_cases(search_catalog, CASES)
    for _ in range(2):
        ranks, neural = await caption_ranks(catalog, CASES)
        print("Caption ranks at five", ranks, "queries using MiniLM", neural)
        assert neural, "No caption received a local reranker score"


async def test_installed_participant_planner_and_video_comparison():
    """Synthetic prompts and generated four-frame controls, no personal media."""
    from indexer.providers import clips
    from indexer.providers.grounding import Grounder

    model = Grounder()
    try:
        speaking = await model.classify("show PERSON_1 speaking", named=True)
        assert speaking.role == "voice" and not speaking.speech and not speaking.visual
        topic = await model.classify("PERSON_1 talking about astronomy", named=True)
        assert topic.role == "voice" and topic.speech == "astronomy"
        motion = await model.classify("PERSON_1 walking down the stairs", named=True)
        assert motion.role == "face" and motion.kind == "motion" and motion.visual
    finally:
        await model.close()
    queries, sequences = zip(*controls(), strict=True)
    try:
        for expected, query in enumerate(queries):
            scores, _ = await clips.moments.compare(query, query, [], [], sequences=sequences)
            assert scores.index(max(scores)) == expected
    finally:
        await clips.moments.shutdown()


async def test_installed_encoder_reads_past_caption_prefix():
    assert local.enabled("text_index")

    async def check():
        return None

    shared = "The meeting continued with a review of the budget and expenses. " * 6
    endings = [
        "A veterinarian vaccinated a litter of puppies.",
        "A violinist rehearsed a concerto with the orchestra.",
        "A rocket carried a satellite into orbit.",
        "The bakery sold fresh loaves of sourdough.",
    ]
    cues = [shared + ending * 3 for ending in endings]
    rows = await text.encode([*cues, *endings], check)
    matrix = local.unpack(b"".join(rows), len(rows), 1024)
    ranks = (matrix[4:] @ matrix[:4].T).argmax(axis=1).tolist()
    print("Long cue selections", ranks)
    assert ranks == list(range(4))


@pytest.mark.parametrize(
    "channel,text_value",
    [("image", "1234567890" * 15), ("subtitle", "㌀" * 340)],
    ids=["visual-numbers", "unicode-expansion"],
)
async def test_installed_encoders_do_not_drop_token_dense_input(channel, text_value):
    import numpy as np

    from indexer.api.routes.similar import question_vector

    async def check():
        return None

    if channel == "image":
        rows = [await question_vector(text_value)]
    else:
        raw = await text.encode([text_value, "a red bicycle"], check)
        rows = local.unpack(b"".join(raw), 2, 1024)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1, atol=0.002)


async def test_rapid_returning_subjects(search_catalog, tmp_path):
    """Each shape returns three times, all inside the previous suppression radius."""
    from statistics import median
    from time import perf_counter

    from eval.hybrid import measure
    from indexer.media.boundaries import hierarchy

    db, user, scope, _, videos, revisions = search_catalog
    prompts, images = zip(*controls(), strict=True)
    path = tmp_path / "rapid.mp4"
    duration, truth = write_control(
        path,
        [base64.b64decode(group[0]) for group in images],
        [(i, 1) for i in (0, 1, 2, 3, 1, 3, 0, 2, 3, 2, 1, 0)],
    )

    async def check():
        return None

    cuts = set()
    batches = await vision.encode(path, duration, check, cuts)
    await vision.save(db, user, batches, revision_id=revisions[0])
    outline = hierarchy(revisions[0], 4000, batches, [], local.image_space(), cuts)
    await db.execute(t.segments.insert(), [scope | part for part in outline])
    times = []
    correct = covered = 0
    for query, spans in zip(prompts, truth, strict=True):
        request = search.Search(
            query=query,
            limit=3,
            filters=search.Filters(video_ids=(videos[0],), channels=("frame",)),
        )
        for trial in range(3):
            start = perf_counter()
            result = await search.search(request, user, db)
            if trial:
                times.append((perf_counter() - start) * 1000)
        hits = result["retrieval"]["items"]
        ticks = [hit["matches"]["frame"]["at"] for hit in hits]
        first, found = measure(ticks, spans)
        correct += first
        covered += found
    print(
        "First", correct, "of 4, covered", covered, "of 12, warm median ms", round(median(times), 2)
    )
    assert correct == 4 and covered == 12


async def test_scene_and_speech_disagree(search_catalog, tmp_path):
    """Offset the text by two shots so every mention points to the wrong color."""
    assert local.enabled() and local.enabled("text_index")
    db, user, scope, _, videos, revisions = search_catalog
    prompts, images = zip(*controls(), strict=True)
    labels = [" ".join(prompt.split()[:3]) for prompt in prompts]
    from indexer.providers.grounding import Grounder
    from indexer.search.nearby import Nearby

    model = Grounder()
    try:
        decisions = [await model.classify(label) for label in labels]
    finally:
        await model.close()
    samples = [base64.b64decode(group[0]) for group in images]
    path = tmp_path / "control.mp4"
    duration, _ = write_control(path, samples, [(i, 5) for i in range(4)])
    assert duration == 4000

    async def check():
        # All media is generated within this fixture.
        return None

    frames = await vision.encode(path, duration, check)
    lines = labels[2:] + labels[:2]
    vectors = await text.encode(lines, check)
    cues = [(i * 1000, (i + 1) * 1000, line) for i, line in enumerate(lines)]
    ids = await publish_captions(search_catalog, cues, "en")
    await text.save(db, user, ids, [0] * len(lines), vectors)
    for i, (times, raw) in enumerate(frames):
        await db.execute(
            t.frame_batches.insert().values(
                **scope,
                revision_id=revisions[0],
                ordinal=i,
                space=local.image_space(),
                times_ms=times,
                embeddings=raw,
            )
        )
    for template, offset in (
        ("{}", 0),
        ("show me {}", 0),
        ("visible {}", 0),
        ("talking about {}", 2),
        ("Where did they mention {}?", 2),
        ("the transcript mentions {}", 2),
    ):
        ranks = []
        for i, subject in enumerate(labels):
            request = search.Search(
                query=template.format(subject),
                filters=search.Filters(video_ids=(videos[0],)),
                limit=4,
            )
            result = await search.search(request, user, db)
            retrieval = result["retrieval"]
            assert not retrieval["missing"] and retrieval["items"]
            assert all(row["video_id"] == videos[0] for row in retrieval["items"])
            order = [row["start_ms"] // 1000 for row in retrieval["items"]]
            expected = (i + offset) % len(lines)
            ranks.append(order.index(expected) + 1 if expected in order else 0)
        print("Ranks at four", template, ranks)

    # Compare the same indexed observations after model interpretation.
    # The database fixture never loads private recordings or permits a re-read.
    positions = []
    for i, (label, decision) in enumerate(zip(labels, decisions, strict=True)):
        body = search.Search(query=label, filters=search.Filters(video_ids=(videos[0],)))
        result = await search.collect_ranked(
            body, user, db, None, None, Nearby(decision, planned=True)
        )
        hits = result["retrieval"]["items"]
        positions.append(
            next((j for j, hit in enumerate(hits, 1) if hit["start_ms"] // 1000 == i), None)
        )
    print("Visual ranks with local planner", positions)
    assert positions == [1] * len(labels)
