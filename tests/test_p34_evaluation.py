import pytest

from eval.score import evaluate


def test_review_budget_measures_distinct_exact_occurrences_at_sample_ticks():
    from eval.hybrid import measure

    spans = [(0, 500), (1000, 1200)]
    assert measure([0, 50, 500], spans) == (True, 1)
    assert measure([500, 1000, 1200], spans) == (False, 1)
    assert measure([499, 1000], spans) == (True, 2)
    assert measure([], spans) == (False, 0)
    assert measure([300, 300], [(0, 500), (100, 450)]) == (True, 1)
    assert measure([499, 300, 300], [(0, 500), (100, 450)]) == (True, 2)


def test_motion_replay_scores_decoded_direction_and_wrong_way_controls():
    from eval.motion_inspection import travel

    assert travel([20, 80, 140]) == 1
    assert travel([140, 80, 20]) == -1
    assert travel([20, 80, 20]) == 0
    assert travel([20, 20, 20]) == 0
    assert travel([20, None, 140]) == 0
    assert travel([]) == 0
    assert travel([20, 80]) == 0


def test_motion_controls_keep_distinct_axes_and_real_decoded_frames(tmp_path):
    from eval.motion_inspection import DURATION, draw, position, travel
    from indexer.api.routes.agent import encode_frame
    from indexer.media.decode import frames

    for subject, direction in [("ball", 1), ("square", -1), ("square", 0)]:
        path = tmp_path / f"{subject}-{direction}.mp4"
        draw(path, subject, 10, 21, direction)
        views = [
            position(encode_frame(image), subject)
            for elapsed, image in frames(path, 0, DURATION, allowed=(0, DURATION))
            if int(elapsed) in (0, 400, 800, 1200, 1600)
        ]
        assert len(views) == 5 and views[0] is None and views[-1] is None
        assert travel(views[1:4]) == direction


def test_single_frame_fixture_keeps_fractional_ticks_and_scores_each_sign_once(tmp_path):
    from eval.brief_text import DURATION, fixture, score
    from indexer.worker.stages.vision import samples

    path = tmp_path / "signs.mp4"
    fixture(path)
    ticks = [ms for ms, *_ in samples(path, DURATION)]
    assert {66, 1266, 2800} <= set(ticks)
    assert len(ticks) < 90
    first = {"start_ms": 66, "end_ms": 100, "label": "blueLantern"}
    late = {**first, "start_ms": 67}
    wrong = {**first, "label": "Blue station"}
    assert score([first, first, late, wrong]) == {"matches": 1, "misses": 2, "extra": 3}
    assert score([]) == {"matches": 0, "misses": 3, "extra": 0}


def test_fast_replay_uses_the_actual_event_boundaries_without_verifier(monkeypatch):
    from uuid import uuid4

    from eval.hybrid import candidates
    from indexer.db.session import settings
    from indexer.search.timeline import Scene, Timeline

    video, chapter = uuid4(), uuid4()
    monkeypatch.setattr(settings, "visual_review_budget", 3)
    timeline = Timeline([Scene(chapter, uuid4(), a, a + 200, (a,)) for a in (0, 200, 400)])
    frames = [(200, 0.32), (400, 0.31), (0, 0.30)]
    assert candidates(video, 600, frames, None, review=False) == [200]
    assert candidates(video, 600, frames, timeline, review=False) == [200, 400, 0]


def test_fast_candidates_can_reach_fourth_occurrence_without_increasing_verifier_budget(
    monkeypatch,
):
    from uuid import uuid4

    from eval.hybrid import candidates
    from indexer.db.session import settings
    from indexer.search.timeline import Scene, Timeline

    video, chapter = uuid4(), uuid4()
    monkeypatch.setattr(settings, "visual_review_budget", 3)
    ticks = [0, 250, 500, 750]
    timeline = Timeline([Scene(chapter, uuid4(), at, at + 250, (at,)) for at in ticks])
    frames = [(at, 0.3) for at in ticks]
    assert candidates(video, 1000, frames, timeline, review=False) == ticks[:3]
    assert candidates(video, 1000, frames, timeline, review=False, depth=4) == ticks
    assert settings.visual_review_budget == 3


def test_hybrid_benchmark_uses_the_identical_first_pass_for_both_modes(monkeypatch):
    from uuid import uuid4

    from eval.hybrid import candidates
    from indexer.db.session import settings
    from indexer.search.timeline import Scene, Timeline

    video, chapter = uuid4(), uuid4()
    timeline = Timeline([Scene(chapter, uuid4(), a, b, (a,)) for a, b in [(0, 6000), (6000, 7000)]])
    monkeypatch.setattr(settings, "visual_review_budget", 2)
    frames = [(0, 0.9), (5000, 0.8), (6000, 0.7)]
    assert candidates(video, 7000, frames, None) == [0, 5000]
    assert candidates(video, 7000, frames, timeline) == [0, 6000]


def test_unique_hits():
    def hit(video, start=0):
        return {"video_id": video, "revision_id": "r1", "start_ms": start, "end_ms": start + 1000}

    truth = {
        "query_id": "q",
        "accepted_occurrences": [hit("a"), hit("a", 3000)],
        "tolerance_ms": 0,
        "source_group": "g",
        "expected_action": "answer",
    }
    prediction = {
        "query_id": "q",
        "ordered_hits": [hit("b"), hit("a"), hit("a")],
        "status": "complete",
    }
    result = evaluate([truth], [prediction])
    assert result["mrr"] == 0.5 and result["recall@10"] == 0.5
    with pytest.raises(ValueError):
        evaluate([truth], [])
    with pytest.raises(ValueError):
        evaluate([truth], [prediction, prediction])
    assert (
        evaluate([truth], [dict(prediction, ordered_hits=[], status="abstain")])["recall@10"] == 0
    )


def test_inventory_parses_without_importing_or_executing_branches():
    from tools.branch_inventory import family_for, python_features, safe

    routes, symbols, flags = python_features("""
raise AssertionError("never run branch code")
@router.post('/sequence')
async def ordered_search():
    parser.add_argument("--resume")
""")
    assert routes == {"POST /sequence"}
    assert symbols == {"ordered_search"}
    assert flags == {"--resume"}
    assert safe("--resume") == "'--resume"
    assert family_for("POST /sequence") == "Links"


def test_pinned_branch_report_accounts_for_every_source_ref():
    import csv
    import json

    from tools.branch_inventory import INVENTORY, ROUTES, SNAPSHOT

    refs = json.loads(SNAPSHOT.read_text(encoding="utf8"))
    with INVENTORY.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["file"], r["blob"]) for r in rows}) == len(rows)
    assert set(refs) == {name for r in rows for name in r["branches"].split(" | ")}
    with ROUTES.open(encoding="utf8") as f:
        routes = list(csv.DictReader(f))
    assert routes and all(row["family"] != "Inspect" for row in routes)
    assert all(len(sha) == 40 for sha in refs.values())


def test_grounding_requires_the_right_source_and_complete_quote():
    from eval.grounding import CASES

    cases = {item.name: item for item in CASES}
    assert len(cases) == len(CASES)
    case = cases["time"]
    assert not case.correct(None)
    assert not case.correct((1, case.candidates[1]))
    assert not case.correct((2, "noon"))
    assert case.correct((2, case.candidates[1]))
    assert cases["absent"].correct(None)
    assert not cases["absent"].correct((1, "pink"))
    assert cases["color"].correct((2, "A solid yellow screen."))
    assert not cases["color"].correct((1, "A yellow screen."))


async def test_bad_model_output_counts_against_all_grounding_cases():
    from unittest.mock import AsyncMock

    from eval.grounding import CASES, measure

    model = AsyncMock()
    model.predict.return_value = "invalid JSON"
    report = await measure(model)
    assert len(report) == len(CASES)
    assert all(not row["correct"] and row["outcome"] == "invalid" for row in report)


def test_event_coverage_counts_overlaps_once_and_penalizes_spill():
    from tools.event_bench import timing

    assert timing([(100, 300), (200, 400), (450, 650)], (150, 550)) == {
        "observed_ms": 500,
        "correct_ms": 350,
        "extra_ms": 150,
        "missed_ms": 50,
        "precision": 0.7,
        "recall": 0.875,
        "iou": 0.6364,
    }
    assert timing([], (0, 500))["recall"] == 0
    with pytest.raises(ValueError):
        timing([(20, 10)], (0, 500))


def test_temporal_retrieval_with_duplicate_missing_and_negative_foreign_hits():
    from eval.compare import compare
    from eval.report import report

    def span(a, b, rev="one"):
        return {"start_ms": a, "end_ms": b, "revision_id": rev, "video_id": "v"}

    a, b = span(0, 1000), span(2000, 3000)
    base = {
        "query_id": "1",
        "source_group": "g",
        "locale": "ta",
        "modalities": ["frame", "voice"],
        "accepted_occurrences": [a, b],
        "expected_action": "answer",
        "tolerance_ms": 50,
    }
    no = dict(base, query_id="2", locale="en", expected_action="abstain", accepted_occurrences=[])
    hit = {
        "query_id": "1",
        "status": "complete",
        "ordered_hits": [span(0, 1000, "other"), span(100, 1000), a],
        "elapsed_ms": 110,
    }
    missing = {"query_id": "2", "status": "failed", "ordered_hits": [], "elapsed_ms": 710}
    data = report([base, no], [hit, missing])
    full = data["all"]
    assert full["queries"] == 2 and full["failures"] == 1
    assert full["missed"] == 1 and full["extra"] == 2
    assert full["map_50"] == 0.25
    assert full["onset_ms"]["p95"] == 100 and full["exit_ms"]["p95"] == 0
    assert full["latency_ms"]["p95"] == 710
    assert full["recall_50"] == 0.5 and full["precision_50"] == pytest.approx(1 / 3)
    assert data["locale"]["en"]["correct_abstention"] == 0
    assert data["locale"]["en"]["map_50"] is None
    assert data["modalities"]["frame+voice"]["queries"] == 2
    assert report([base], [dict(hit, ordered_hits=[a, b])])["all"]["map_50_95"] == 1
    assert compare([base], [hit], [dict(hit, ordered_hits=[a, b])])["ap_50"]["delta"] == 0.75
    with pytest.raises(ValueError):
        report([base], [dict(hit, ordered_hits=[a] * 10 + [span(-1, 12)])])
    with pytest.raises(ValueError):
        report([base], [dict(hit, elapsed_ms=float("nan"))])


def test_temporal_assignment_reassigns_early_hit_and_rejects_cross_revision():
    from eval.report import report

    a = {"start_ms": 0, "end_ms": 1000, "revision_id": "r1", "video_id": "v"}
    b = dict(a, start_ms=500, end_ms=1500)
    truth = {
        "query_id": "1",
        "accepted_occurrences": [a, b],
        "expected_action": "answer",
        "tolerance_ms": 500,
    }
    hits = {"query_id": "1", "status": "complete", "ordered_hits": [dict(a, end_ms=1500), a]}
    scores = report([truth], [hits])["all"]
    assert scores["map_50"] == 1 and scores["missed"] == 0
    assert scores["map_50_95"] == pytest.approx(0.55)
    assert scores["latency_ms"]["count"] == 0
    wrong = dict(hits, ordered_hits=[dict(a, revision_id="old")])
    scores = report([truth], [wrong])["all"]
    assert scores["map_50_95"] == 0 and scores["missed"] == 2
    assert scores["onset_ms"]["p50"] is None
    with pytest.raises(ValueError):
        report([dict(truth, accepted_occurrences=[a, a])], [hits])


def test_temporal_assignment_stops_revisiting_exhausted_labels():
    from eval.temporal import assign, candidates

    inspected = 0

    class Counted(list):
        def __iter__(self):
            nonlocal inspected
            for edge in super().__iter__():
                inspected += 1
                yield edge

    cluster = [("v", "r", t, t + 5000) for t in range(0, 80, 5)]
    later = ("v", "r", 10000, 15000)
    hits = [*cluster * 8, later]
    edges = [Counted(row) for row in candidates([*cluster, later], hits)]
    ranks, choices = assign(edges, 50)
    assert ranks == [*range(1, 17), len(hits)]
    assert list(choices.items()) == [*enumerate(range(16)), (len(hits) - 1, 16)]
    # A repeat may prove the cluster full once, even with a free label elsewhere.
    assert inspected <= 2 * sum(map(len, edges))


def test_temporal_assignment_matches_unpruned_shortest_paths():
    from random import Random

    from eval.temporal import assign

    def reference(edges, threshold):
        # Carry the complete path on a small graph, in ranked tie-break order.
        chosen = {}
        for root in range(len(edges)):
            owner = {target: rank for rank, target in chosen.items()}
            paths = [(root, [])]
            visited = set()
            for rank, path in paths:
                for _, target, percent in edges[rank]:
                    if percent < threshold or target in visited:
                        continue
                    visited.add(target)
                    extended = [*path, (rank, target)]
                    if target in owner:
                        paths.append((owner[target], extended))
                    else:
                        chosen.update(extended)
                        break
                else:
                    continue
                break
        return [rank + 1 for rank in chosen], list(chosen.items())

    rng = Random(684)
    for _ in range(100):
        edges = [
            sorted(
                [(p / 100, i, p) for i in range(6) if (p := rng.randrange(35, 101, 5)) >= 50],
                key=lambda edge: (-edge[0], edge[1]),
            )
            for _ in range(12)
        ]
        for threshold in range(50, 100, 5):
            ranks, choices = assign(edges, threshold)
            assert (ranks, list(choices.items())) == reference(edges, threshold)
