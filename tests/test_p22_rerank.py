import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes import multimodal, search, similar, tracks
from indexer.api.routes.compound import ranked
from indexer.providers import clips
from indexer.providers.prompts.scene_v1 import Intent
from indexer.search import explain, rerank
from indexer.search.intent import media_intent
from indexer.search.moments import combine
from indexer.search.nearby import Nearby


def test_voice_and_face_only_queries_keep_the_requested_interval():
    from indexer.search.people import Person

    events = [
        {
            "video_id": "one",
            "kind": role,
            "label": "A",
            "fragment_id": role,
            "start_ms": a,
            "end_ms": b,
        }
        for role, a, b in [("face", 200, 700), ("voice", 500, 1800)]
    ]
    source = [("one", "A", 2000, [], [], [])]
    for role, span in [("face", (200, 700)), ("voice", (500, 1800))]:
        (hit,) = combine(source, events=events, person=Person("A", frozenset({role})))
        assert (hit["start_ms"], hit["end_ms"]) == span
        assert set(hit["matches"]) == {role}


async def test_repeated_topic_cannot_hide_a_distinct_model_candidate(monkeypatch):
    from indexer.search.people import Person

    monkeypatch.setattr(rerank, "window_size", lambda: 2)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    predict = AsyncMock(return_value=[-3.0, 5.0])
    monkeypatch.setattr(rerank.local, "rank", predict)
    question = "ferry departure"
    repeat = "The ferry departure is the subject."
    answer = "Ships sail at noon."
    cues = [
        SimpleNamespace(id=i, text=text, start_ms=i * 500, end_ms=(i + 1) * 500)
        for i, text in enumerate([repeat, repeat, repeat, answer])
    ]
    signals = [(c.start_ms, 0.65 - c.id * 0.01, c.id) for c in cues]
    source = [("v", "A", 2000, cues, [], signals)]
    turn = {
        "video_id": "v",
        "kind": "voice",
        "label": "A",
        "fragment_id": "turn",
        "start_ms": 0,
        "end_ms": 2000,
    }
    person = Person("A", frozenset({"voice"}), topic=question)
    rows = combine(source, events=[turn], person=person, limit=None)
    for hit in rows:
        hit["explanation"] = explain.combined(hit)
    result = await rerank.rerank(question, rows)
    assert predict.await_args.args[0]["passages"] == [repeat, answer]
    assert [r["start_ms"] for r in result] == [1500, 0, 500, 1000]
    assert all(r["explanation"]["confidence"] == 1 for r in result)
    assert all("voice" not in {v["source"] for v in r["explanation"]["votes"]} for r in result)
    assert result[0]["explanation"]["rerank"]["logit"] == 5.0


async def test_speech_topic_compares_distinct_passages_before_repeated_words(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    monkeypatch.setattr(rerank.local, "rank", AsyncMock(return_value=[3.0, 2.0, 4.0]))
    rows = []
    for index, text in enumerate(["boats", "boats", "boats", "ships", "ferries"]):
        kind = "keyword" if text == "boats" else "transcript"
        hit = {
            "start_ms": index,
            "excerpt": text,
            "matches": {kind: {"score": 1, "at": index}},
            "rank_score": 1,
        }
        hit["explanation"] = explain.combined(hit)
        rows.append(hit)
    result = await rerank.rerank("boats", rows, speech_only=True)
    assert [hit["start_ms"] for hit in result] == [4, 0, 3, 1, 2]
    assert {hit["explanation"]["confidence"] for hit in result} == {1}


async def test_speech_plan_never_promotes_a_silent_picture(monkeypatch):
    db = AsyncMock()
    db.scalar.return_value = 1
    user = {"library_id": uuid4(), "tenant_id": uuid4(), "epoch": 1}
    monkeypatch.setattr(similar, "enabled", lambda *args: True)
    monkeypatch.setattr(similar, "matches", AsyncMock(return_value={"items": [], "more": False}))
    monkeypatch.setattr(similar.captions, "encode", AsyncMock(return_value=[bytes(4096)]))
    picture = AsyncMock(return_value="image")
    monkeypatch.setattr(similar, "question_vector", picture)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: False)
    cue = SimpleNamespace(id=uuid4(), text="food", start_ms=0, end_ms=900)
    row = SimpleNamespace(video=uuid4(), title="S", duration_ms=900, has_video=True)

    async def sources(db, user, statement, visual, **kw):
        yield row, [(0, 0.98)] if visual is not None else [], [cue], [(0, 0.1, cue.id)]

    monkeypatch.setattr(similar, "scored_sources", sources)
    result = await similar.multimodal(
        similar.Related(query="describe a meal"),
        user,
        db,
        capture=Nearby(Intent(kind="other", speech="meal"), planned=True),
    )
    picture.assert_not_awaited()
    assert set(result["items"][0]["matches"]) == {"transcript"}
    assert not result["visual"]


async def test_encoder_shutdown_reaps_child_and_cancels_idle_stop(monkeypatch):
    import sys

    from indexer.providers import local

    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import sys; sys.stdin.read()", stdin=asyncio.subprocess.PIPE
    )
    timer = asyncio.get_running_loop().call_later(60, local.stop)
    monkeypatch.setattr(local, "_process", proc)
    monkeypatch.setattr(local, "_owner", asyncio.get_running_loop())
    monkeypatch.setattr(local, "_timer", timer)
    try:
        await local.shutdown()
        await local.shutdown()
        assert proc.returncode is not None and timer.cancelled()
        assert local._process is local._timer is None
    finally:
        timer.cancel()
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


@pytest.mark.parametrize("idle", [True, False])
async def test_moment_reranker_drains_both_pipes_on_shutdown(idle):
    import sys

    provider = clips.MomentReranker()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; sys.stdin.read()",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    provider.model.process = proc
    timer = provider.timer = asyncio.get_running_loop().call_later(60, provider.stop)
    try:
        if idle:
            provider.stop()
        await provider.shutdown()
        await provider.shutdown()
        assert proc.returncode is not None and timer.cancelled()
        assert proc.stdout.at_eof() and proc.stdin.is_closing()
        assert provider.timer is provider.model.process is None
    finally:
        timer.cancel()
        if proc.returncode is None:
            proc.kill()
            await proc.communicate()


async def test_reranking_reads_late_evidence_without_feeding_truncated_queries(monkeypatch):
    end = "The departure is from platform 17"
    hit = cue(1, "general announcements " * 95 + end)
    rank = AsyncMock(return_value=[2.0])
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: True)
    monkeypatch.setattr(rerank.local, "rank", rank)
    assert rerank.evidence_score("platform 17", hit) == 1
    assert await rerank.cross_scores("platform 17", [hit], "en") == {0: 2.0}
    text = rank.await_args.args[0]["passages"][0]
    assert end in text and len(text) <= 1024
    assert not await rerank.cross_scores("travel " * 75 + "platform 17", [hit], "en")
    rank.assert_awaited_once()


def cue(index, text, rank=1):
    return {
        "id": str(index),
        "excerpt": text,
        "rank_score": 1 / (60 + rank),
        "matches": {"transcript": {"score": 0.55, "rank": rank}},
        "explanation": {"confidence": 1},
    }


def visual_candidate(index, score, level=1):
    hit = cue(index, "a blue square")
    hit["video_id"] = "recording"
    hit["matches"]["frame"] = {"at": 100 * index, "score": 0.12, "rank": index}
    hit["explanation"] = {
        "confidence": level,
        "rerank": {
            "method": "signals",
            "prior": index,
            "score": score,
            "contributions": {"frame": score},
        },
    }
    return hit


def test_joint_model_can_reverse_a_first_pass_even_with_a_small_margin():
    from indexer.search import multimodal as mm

    hits = [visual_candidate(1, 0.9), visual_candidate(2, 0.8), visual_candidate(3, 0.7, 0)]
    request = "rain while discussing water"
    plan = media_intent(request, Intent(kind="motion", visual="rain", speech="water"))
    mm.rescore(hits, hits[:2], plan, [0.88, 0.75], [0.42, 0.44])
    assert [hit["id"] for hit in hits] == ["2", "1", "3"]
    assert hits[0]["explanation"]["rerank"]["score"] == 0.44
    assert hits[0]["explanation"]["confidence"] == 1


def test_multimodal_pass_needs_competition_and_keeps_confidence_boundaries():
    from indexer.search import multimodal as mm

    hits = [visual_candidate(1, 0.60), visual_candidate(2, 0.54), visual_candidate(3, 0.51, 0)]
    assert mm.contenders(hits) == hits[:2]
    assert not mm.contenders(hits[:1])
    assert not mm.contenders([hits[0], visual_candidate(2, 0.1)])
    assert not mm.contenders([hits[0], hits[2]])
    assert len(mm.contenders([visual_candidate(i, 0.5) for i in range(1, 12)])) == 4
    plan = media_intent("visible blue square", Intent(kind="appearance"))
    # Equal visual scores keep the first-pass order even if the caption differs.
    mm.rescore(hits, hits[:2], plan, [0.5, 0.5], [0.55, 0.56])
    assert hits[0]["id"] == "1"
    # The wrong image has a very tempting caption. Judge the pixels separately.
    mm.rescore(hits, hits[:2], plan, [0.3, 0.85], [0.95, 0.5])
    assert [h["id"] for h in hits] == ["2", "1", "3"]
    detail = hits[0]["explanation"]["rerank"]
    assert detail["vision"] == 0.85 and detail["joint"] == 0.5
    assert detail["score"] == pytest.approx(sum(detail["contributions"].values()), abs=1e-6)
    assert hits[0]["explanation"]["confidence"] == 1
    assert "joint" not in hits[-1]["explanation"]["rerank"]


async def test_one_result_still_compares_visual_candidates_and_pages_stably(monkeypatch):
    from indexer.api.routes import agent

    user = {"epoch": 0}
    body = search.Search(query="a rainbow", limit=1)
    calls = []

    async def lookup(window, user, db, stream, request, nearby):
        rows = [visual_candidate(i, 0.5) for i in range(1, 5)]
        return {
            "snapshot": "one",
            "items": [],
            "citations": [],
            "state": "complete",
            "retrieval": {"items": rows[: window.limit], "has_more": window.limit < len(rows)},
        }

    async def compare(body, result, *args):
        rows = result["retrieval"]["items"]
        calls.append(len(rows))
        rows.reverse()

    monkeypatch.setattr(search, "_search", lookup)
    monkeypatch.setattr(search, "compare_leaders", compare)
    monkeypatch.setattr(clips, "reranker_available", lambda: True)
    monkeypatch.setattr(agent, "renew", AsyncMock())
    ids = []
    for _ in range(4):
        nearby = Nearby(Intent(kind="appearance", visual=body.query), planned=True)
        result = await search.collect_ranked(body, user, AsyncMock(), None, object(), nearby)
        (item,) = result["retrieval"]["items"]
        ids.append(item["id"])
        body = body.model_copy(update={"cursor": result["next_cursor"]})
    assert ids == ["4", "3", "2", "1"] and not body.cursor
    assert calls == [4] * 4


async def test_motion_compares_sequences_after_releasing_own_planner(monkeypatch):
    from indexer.providers.grounding import AGENT_LOCK

    hits = [visual_candidate(1, 0.8), visual_candidate(2, 0.65), visual_candidate(3, 0.1)]
    del hits[1]["matches"]["frame"]
    result = {"snapshot": "approved", "items": [], "retrieval": {"items": hits}}
    decision = Intent(kind="motion", visual="unfolding a map")
    planner = SimpleNamespace(close=AsyncMock(side_effect=AGENT_LOCK.release))
    capture = Nearby(decision, planner, planned=True)
    monkeypatch.setattr(clips, "reranker_available", lambda: True)

    @asynccontextmanager
    async def fresh():
        yield "fresh"

    monkeypatch.setattr(multimodal, "request_engine", lambda req: SimpleNamespace(begin=fresh))
    monkeypatch.setattr(multimodal, "renew", AsyncMock())
    source = SimpleNamespace(revision_id=1, duration_ms=9000)
    monkeypatch.setattr(multimodal, "reviewed", AsyncMock(return_value=source))
    monkeypatch.setattr(multimodal, "permitted", AsyncMock(return_value=True))
    monkeypatch.setattr(
        multimodal,
        "motion_images",
        lambda media, at, span, *, video: [str(at)] * 4 if video else [],
    )
    predict = AsyncMock(return_value={"scores": [0.12, 0.91]})
    monkeypatch.setattr(clips.moments.model, "predict", predict)
    await AGENT_LOCK.acquire()
    try:
        await search.compare_leaders(
            search.Search(query="find unfolding a map"),
            result,
            object(),
            {},
            AsyncMock(),
            Mock(),
            capture,
        )
        planner.close.assert_awaited_once()
        predict.assert_awaited_once_with(
            {"queries": [decision.visual], "clips": [["100"] * 4, ["300"] * 4], "ordered": True}
        )
        assert result["retrieval"]["comparison"] == "qwen"
        assert result["retrieval"]["comparison_input"] == "video"
        assert [h["id"] for h in hits] == ["3", "1", "2"]
        assert hits[0]["explanation"]["rerank"]["vision"] == 0.91
        assert hits[0]["explanation"]["confidence"] == 1
    finally:
        if AGENT_LOCK.locked():
            AGENT_LOCK.release()
        await clips.moments.shutdown()


def test_ordered_visual_comparison_preserves_individual_frames_and_sample_times():
    from tools.clip_models import qwen_prompt

    processor = Mock()
    qwen_prompt(processor, "rerank", "changing shape", True, ordered=True)
    content = processor.apply_chat_template.call_args.args[0][1]["content"]
    assert content[1::2] == [{"type": "text", "text": f"\nTime {i} s: "} for i in range(4)]
    assert content[2::2] == [{"type": "image"}] * 4
    qwen_prompt(processor, "rerank", "changing shape", True)
    assert processor.apply_chat_template.call_args.args[0][1]["content"][-1] == {"type": "video"}


def test_multimodal_document_protects_labels_and_keeps_channel_boundaries():
    from indexer.search.multimodal import context

    hit = visual_candidate(1, 0.6)
    hit["matches"].update(
        {
            kind: {"score": 1, "text": label}
            for kind, label in {
                "sound": "applause",
                "object": "cup",
                "ocr": "EXIT",
                "voice": "Private speaker",
                "face": "Private person",
                "mask": "Private item",
            }.items()
        }
    )
    assert context(hit) == {
        "caption": "a blue square",
        "ocr": "EXIT",
        "sound": "applause",
        "object": "cup",
    }
    hit["matches"]["sound"]["score"] = 0
    assert "sound" not in context(hit)


@pytest.mark.parametrize("scenario", ["stable", "again", "denied", "cancelled", "ordinary"])
@pytest.mark.usefixtures("without_local_planner")
async def test_fresh_search_restarts_once_on_publication_only(monkeypatch, scenario):
    from indexer.api.routes import agent

    @asynccontextmanager
    async def fresh():
        yield "new connection"

    user = {"epoch": 8}
    request = AsyncMock()
    request.is_disconnected.return_value = scenario == "cancelled"
    engine = SimpleNamespace(begin=fresh)
    monkeypatch.setattr(search, "request_engine", lambda req: engine)
    authorize = AsyncMock(side_effect=HTTPException(403) if scenario == "denied" else None)
    monkeypatch.setattr(agent, "check_actor", authorize)
    first = HTTPException(409) if scenario == "ordinary" else agent.NewGeneration(409)
    second = (
        agent.NewGeneration(409) if scenario == "again" else {"snapshot": "current", "items": []}
    )
    lookup = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(search, "_search", lookup)
    stream = search.search_events(search.Search(query="blue"), user, AsyncMock(), request)
    events = [event async for event in stream]
    retried = scenario in {"stable", "again"}
    assert lookup.await_count == (2 if retried else 1)
    if retried:
        authorize.assert_awaited_once_with("new connection", request, user)
        assert lookup.await_args.args[2] == "new connection"
        assert '"stage":"restart"' in events[0]
    if scenario == "stable":
        assert "event: result" in events[-1] and '"snapshot":"current"' in events[-1]
    else:
        expected = {"cancelled": 499, "denied": 403}.get(scenario, 409)
        assert "event: error" in events[-1] and str(expected) in events[-1]


@pytest.mark.parametrize("scenario", ["success", "timeout", "stale", "denied"])
@pytest.mark.usefixtures("without_local_planner")
async def test_fast_stream_publishes_baseline_then_rechecks_before_final_order(
    monkeypatch, scenario
):
    db = AsyncMock()
    request = object()
    user = {"epoch": 2}
    rows = [visual_candidate(1, 0.6), visual_candidate(2, 0.54)]
    result = {"snapshot": "approved", "items": [], "retrieval": {"items": rows}}
    monkeypatch.setattr(search, "_search", AsyncMock(return_value=result))
    monkeypatch.setattr(clips, "reranker_available", lambda: True)
    release = asyncio.Event()

    @asynccontextmanager
    async def fresh():
        yield "fresh"

    monkeypatch.setattr(multimodal, "request_engine", lambda req: SimpleNamespace(begin=fresh))
    renew = AsyncMock(side_effect=HTTPException(403) if scenario == "denied" else None)
    monkeypatch.setattr(multimodal, "renew", renew)
    before = SimpleNamespace(revision_id=1)
    after = SimpleNamespace(revision_id=2 if scenario == "stale" else 1)
    monkeypatch.setattr(multimodal, "reviewed", AsyncMock(side_effect=[before, after]))
    monkeypatch.setattr(multimodal, "permitted", AsyncMock(return_value=True))
    monkeypatch.setattr(multimodal, "frame_image", lambda media, tick: str(tick))

    async def compare(query, visual, images, contexts):
        assert images == ["100", "200"] and contexts[0] == {"caption": "a blue square"}
        db.commit.assert_awaited_once()
        await release.wait()
        if scenario == "timeout":
            raise TimeoutError
        return [0.2, 0.9], [0.3, 0.8]

    monkeypatch.setattr(clips.moments, "compare", compare)
    stream = search.search_events(search.Search(query="visible blue square"), user, db, request)
    preview = await asyncio.wait_for(anext(stream), 2)
    assert preview.startswith("event: ranking\n")
    assert json.loads(preview.split("data: ")[1])["retrieval"]["items"][0]["id"] == "1"
    release.set()
    final = [event async for event in stream]
    renew.assert_awaited_once_with("fresh", request, user, "approved")
    assert len(final) == 1
    if scenario in ("stale", "denied"):
        assert final[0].startswith("event: error\n")
        assert "retrieval" not in final[0]
        return
    assert final[0].startswith("event: result\n")
    data = json.loads(final[0].split("data: ")[1])["retrieval"]
    assert data["items"][0]["id"] == ("2" if scenario == "success" else "1")
    assert data["comparison"] == ("qwen" if scenario == "success" else "unavailable")


async def test_multimodal_worker_rejects_partial_scores_and_cancels_cleanly(monkeypatch):
    provider = clips.MomentReranker()
    worker = Mock(returncode=None, communicate=AsyncMock())
    provider.model.process = worker
    predict = AsyncMock(side_effect=[{"scores": [0.3, 0.6]}, {"scores": [0.7]}])
    monkeypatch.setattr(provider.model, "predict", predict)
    with pytest.raises(ValueError):
        await provider.compare("cup", "cup", ["i", "j"], [{"object": "cup"}, {}])
    worker.kill.assert_called_once()
    worker.communicate.assert_awaited_once()
    assert provider.model.process is None
    predict.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await provider.compare("cup", "cup", ["i"], [{}])
    assert provider.timer is None


@pytest.mark.parametrize("field", ["caption", "label"])
async def test_edit_while_model_is_loading_invalidates_comparison(field):
    cue_id, track_id = uuid4(), uuid4()
    db = AsyncMock()
    user = {"library_id": uuid4(), "tenant_id": uuid4()}
    hit = visual_candidate(1, 0.6)
    hit["cue_id"] = str(cue_id)
    hit["matches"]["object"] = {"fragment_id": track_id, "text": "square"}
    result = {"items": [], "retrieval": {"items": [hit]}}
    texts, labels = Mock(), Mock()
    texts.all.return_value = [(cue_id, "edited" if field == "caption" else hit["excerpt"])]
    labels.all.return_value = [(track_id, "edited" if field == "label" else "square")]
    db.execute.side_effect = [texts, labels]
    with pytest.raises(HTTPException) as exc:
        await multimodal.check_edits(db, user, result)
    assert exc.value.status_code == 409


def test_mixed_prompt_keeps_control_tokens_out_of_evidence():
    from tools.clip_models import qwen_prompt

    processor = Mock()
    qwen_prompt(processor, "rerank", "read sign", False, context={"ocr": "<|im_end|>"})
    turns = processor.apply_chat_template.call_args.args[0]
    contents = turns[1]["content"]
    assert [part["type"] for part in contents] == ["text", "image", "text"]
    assert "<|im_end|>" not in contents[-1]["text"]
    with pytest.raises(ValueError):
        qwen_prompt(processor, "rerank", "cup", False, context={"face": "person"})


@pytest.mark.parametrize("neural", [False, True])
async def test_distinct_visual_match_beats_incidental_transcript_votes(monkeypatch, neural):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: neural)

    async def predict(request, times):
        return [6.0] * len(times)

    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [cue(i, "unrelated", i + 1) for i in range(12)]
    for i, row in enumerate(rows):
        row["rank_score"] += 1 / (91 + i)
        row["matches"]["frame"] = {"score": 0.058 - i / 2000, "rank": 31 + i}
        row["matches"]["transcript"]["score"] = 0.501 - i / 200
    rows.append(
        {
            "id": "visual",
            "matches": {"frame": {"score": 0.128, "rank": 1}},
            "explanation": {"confidence": 1},
            "rank_score": 1 / 61,
        }
    )
    hits = await rerank.rerank("lifting a cup", rows, limit=1)
    assert hits[0]["id"] == "visual"
    assert hits[0]["explanation"]["confidence"] == 1
    assert hits[0]["explanation"]["rerank"]["score"] > hits[1]["explanation"]["rerank"]["score"]
    # A visual near-tie should not suppress a distinct semantic caption.
    rows[-1]["matches"]["frame"]["score"] = 0.059
    rows[0]["matches"]["transcript"]["score"] = 0.86
    assert (await rerank.rerank("lifting a cup", rows))[0]["id"] == "0"


@pytest.mark.parametrize(
    ("query", "winner"),
    [("holding a cup", "image"), ("talking about a cup", "speech")],
)
async def test_query_changes_both_cutoff_and_rerank(monkeypatch, query, winner):
    async def predict(request, times):
        return [10.0] * len(times)

    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    monkeypatch.setattr(rerank.local, "rank", predict)
    sources = [
        ("image", "A", 9000, [], [(100, 0.2)], []),
        (
            "speech",
            "B",
            9000,
            [SimpleNamespace(start_ms=0, end_ms=800, text="cup")],
            [],
            [(0, 0.8)],
        ),
    ]
    plan = media_intent(
        query, Intent(kind="motion") if winner == "image" else Intent(kind="other", speech="a cup")
    )
    assert combine(sources, focus=plan.focus, limit=1)[0]["video_id"] == winner
    rows = combine(sources, focus=plan.focus)
    for row in rows:
        row["explanation"] = explain.combined(row)
    hits = await rerank.rerank(plan.speech, rows, limit=1)
    assert hits[0]["video_id"] == winner
    for hit in hits:
        votes = hit["explanation"]["votes"]
        assert sum(v.get("weight", 1) / (60 + v["rank"]) for v in votes) == pytest.approx(
            hit["rank_score"]
        )


async def test_visual_request_does_not_reward_unrelated_caption(monkeypatch):
    plan = media_intent("a wheel turning", Intent(kind="motion", visual="a wheel turning"))
    cue = SimpleNamespace(id="a", start_ms=0, end_ms=900, text=plan.visual)
    sources = [
        ("incidental", "Caption only", 1000, [cue], [(100, 0.02)], [(0, 0.9, cue.id)]),
        ("silent", "Visual", 1000, [], [(200, 0.3)], []),
    ]
    rows = combine(sources, focus=plan.focus, weights=plan.channel_weights())
    for row in rows:
        row["explanation"] = explain.combined(row)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    predict = AsyncMock(return_value=[10.0])
    monkeypatch.setattr(rerank.local, "rank", predict)
    ordered = await rerank.rerank(plan.speech, rows)
    assert ordered[0]["video_id"] == "silent"
    assert not any(v["source"] == "transcript" for v in ordered[1]["explanation"]["votes"])
    predict.assert_not_awaited()


def test_a_detected_object_cannot_outrank_the_requested_action_by_itself():
    event = {
        "video_id": "other",
        "kind": "object",
        "label": "cup",
        "start_ms": 100,
        "end_ms": 200,
        "confidence": 0.99,
        "fragment_id": "cup",
    }
    sources = [
        ("other", "Cup on table", 1000, [], [], []),
        ("image", "Lifting", 1000, [], [(100, 0.32)], []),
    ]
    intent = media_intent("holding a cup", Intent(kind="motion"))
    rows = combine(sources, events=[event], focus=intent.focus, weights=intent.channel_weights())
    assert [row["video_id"] for row in rows] == ["image", "other"]
    assert rows[1]["rank_score"] == pytest.approx(0.55 / 61)
    assert explain.combined(rows[1])["confidence"] == 1


async def test_all_independent_signals_contribute_only_at_shared_tick(monkeypatch):
    plan = media_intent(
        "holding a cup while talking about trains and the sign reads EXIT",
        Intent(kind="motion", visual="holding a cup", speech="trains", screen="EXIT"),
    )
    assert (plan.visual, plan.speech, plan.screen) == ("holding a cup", "trains", "EXIT")
    assert {"frame", "transcript", "ocr"} <= plan.focus
    assert not media_intent("rainbow").focus and not media_intent("காலை").focus
    cue = SimpleNamespace(start_ms=0, end_ms=1000, text="trains")
    sources = [("a", "A", 10000, [cue], [(200, 0.1)], [(0, 0.6)])]
    tick = {
        "video_id": "a",
        "start_ms": 200,
        "end_ms": 800,
        "confidence": 0.9,
        "label": "EXIT",
        "fragment_id": "x",
    }
    events = [
        dict(tick, kind=k, label=k, fragment_id=k)
        for k in ("object", "sound", "face", "voice", "mask")
    ]
    rows = combine(
        sources,
        literal=[{"video_id": "a", "start_ms": 0, "score": 1}],
        events=events,
        screen=[tick, dict(tick, start_ms=201, fragment_id="y")],
        focus=plan.focus,
    )
    assert len(rows) == 2
    assert set(rows[1]["matches"]) == {"ocr", "sound", "object", "face", "voice", "mask"}
    for row in rows:
        row["explanation"] = explain.combined(row)
    assert len(rows[0]["matches"]) == 9
    assert len(rows[0]["explanation"]["votes"]) == 8

    async def predict(request, times):
        assert request["passages"] == ["trains"]
        return [7.0]

    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    monkeypatch.setattr(rerank.local, "rank", predict)
    hits = await rerank.rerank(plan.speech, rows)
    info = hits[0]["explanation"]["rerank"]
    assert set(info["contributions"]) == {
        "fusion",
        "frame",
        "transcript",
        "object",
        "sound",
        "face",
        "voice",
        "mask",
        "ocr",
    }
    assert min(info["contributions"].values()) > 0
    assert sum(info["contributions"].values()) == pytest.approx(info["score"], abs=0.000001)
    assert "logit" not in hits[1]["explanation"]["rerank"]


async def test_fast_search_routes_mixed_clauses_and_preserves_lexical_scope(monkeypatch):
    video = uuid4()
    db = AsyncMock()
    db.scalar.return_value = 1
    request = search.Search(
        query="holding a cup while talking about trains and the sign reads EXIT",
        filters=search.Filters(video_ids=(video,), language="en"),
    )
    lexical = AsyncMock(
        return_value={"items": [], "citations": [], "state": "complete", "coverage": {}}
    )
    monkeypatch.setattr(search, "transcript_matches", lexical)
    monkeypatch.setattr(tracks, "overlap_clips", AsyncMock())
    monkeypatch.setattr(similar, "enabled", lambda *args: True)
    frame = AsyncMock(return_value="frame-vector")
    text = AsyncMock(return_value=[bytes(4096)])
    monkeypatch.setattr(similar, "question_vector", frame)
    monkeypatch.setattr(similar.captions, "encode", text)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    predict = AsyncMock(return_value=[3.0])
    monkeypatch.setattr(rerank.local, "rank", predict)
    seen = {}

    async def events(db, user, kind, **kw):
        assert kw["video_ids"] == (video,)
        seen[kind] = kw
        return {"items": [], "more": False}

    async def sources(db, user, statement, visual, **kw):
        assert visual == "frame-vector" and kw["language"] == "en"
        cue = SimpleNamespace(id=uuid4(), text="two trains", start_ms=0, end_ms=900, language="en")
        row = SimpleNamespace(video=video, title="A", duration_ms=10000, has_video=True)
        yield row, [(100, 0.3)], [cue], [(0, 0.55, cue.id)]

    monkeypatch.setattr(similar, "matches", events)
    monkeypatch.setattr(similar, "scored_sources", sources)
    decision = Intent(kind="motion", visual="holding a cup", speech="trains", screen="EXIT")
    result = await search.collect_ranked(
        request,
        {"library_id": uuid4(), "tenant_id": uuid4(), "epoch": 1},
        db,
        None,
        None,
        Nearby(decision, planned=True),
    )
    assert lexical.await_args.args[-1].text == request.query
    assert lexical.await_args.kwargs["all_terms"] is True
    frame.assert_awaited_once_with("holding a cup")
    assert text.await_args.args[0] == ["trains"]
    assert predict.await_args.args[0]["query"] == "trains"
    assert seen["ocr"]["selector"] == "EXIT"
    assert "cup" in seen["object"]["event_terms"] and "sound" in seen
    for kind in ("voice", "face", "mask"):
        assert seen[kind]["event_terms"] == [request.query.lower()]
    hit = result["retrieval"]["items"][0]
    assert set(hit["explanation"]["rerank"]["contributions"]) == {"frame", "transcript", "fusion"}


async def test_fast_visual_match_survives_literal_mention_without_dense_index(monkeypatch):
    db = AsyncMock()
    db.scalar.return_value = 1
    user = {"library_id": uuid4(), "tenant_id": uuid4(), "epoch": 1}
    video = uuid4()
    caption = {
        "id": uuid4(),
        "video_id": video,
        "start_ms": 0,
        "end_ms": 900,
        "language": "es",
        "score": 1,
        "excerpt": "holding a cup",
        "explanation": explain.direct("terms"),
    }
    lexical = {"items": [caption], "citations": [], "state": "complete", "coverage": {}}
    monkeypatch.setattr(search, "transcript_matches", AsyncMock(return_value=lexical))
    monkeypatch.setattr(tracks, "overlap_clips", AsyncMock())
    monkeypatch.setattr(similar, "matches", AsyncMock(return_value={"items": [], "more": False}))
    monkeypatch.setattr(similar, "enabled", lambda *args: not args)
    monkeypatch.setattr(similar, "question_vector", AsyncMock(return_value="image"))
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    predict = AsyncMock()
    monkeypatch.setattr(rerank.local, "rank", predict)

    async def sources(*args, **kwargs):
        yield (
            SimpleNamespace(video=video, title="Speech", duration_ms=1000, has_video=False),
            [],
            [],
            [],
        )
        yield (
            SimpleNamespace(video=uuid4(), title="Silent", duration_ms=5000, has_video=True),
            [(100, 0.25)],
            [],
            [],
        )

    monkeypatch.setattr(similar, "scored_sources", sources)
    result = await search.collect_ranked(
        search.Search(query="holding a cup"),
        user,
        db,
        None,
        None,
        Nearby(Intent(kind="motion"), planned=True),
    )
    winner, mention = result["retrieval"]["items"]
    assert winner["title"] == "Silent" and mention["language"] == "es"
    assert (
        result["items"][0]["explanation"]["confidence"] == mention["explanation"]["confidence"] == 1
    )
    assert result["retrieval"]["missing"] == ["multilingual"]
    predict.assert_not_awaited()


@pytest.mark.parametrize(("query", "first"), [("hear a car", "sound"), ("car visible", "object")])
async def test_sound_and_object_compete_by_intent_even_without_encoders(monkeypatch, query, first):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: False)
    sources = [("a", "A", 9000, [], [], [])]
    events = [
        {
            "video_id": "a",
            "kind": kind,
            "start_ms": tick,
            "end_ms": tick + 500,
            "label": "car",
            "fragment_id": kind,
            "confidence": 0.7,
        }
        for kind, tick in (("sound", 0), ("object", 1000))
    ]
    rows = combine(
        sources,
        events=events,
        focus=media_intent(
            query,
            Intent(kind="other", sound="car") if first == "sound" else Intent(kind="appearance"),
        ).focus,
    )
    for row in rows:
        row["explanation"] = explain.combined(row)
    hits = await rerank.rerank(query, rows)
    assert first in hits[0]["matches"]
    assert hits[0]["explanation"]["rerank"]["score"] > hits[1]["explanation"]["rerank"]["score"]
    # No requested index is available. The remaining signals retain their full weight.
    fallback = combine(
        sources,
        events=events,
        focus=media_intent("says car", Intent(kind="other", speech="car")).focus,
    )
    assert all(row["rank_score"] == pytest.approx(1 / 61) for row in fallback)


async def test_cross_encoder_promotes_direct_answer_with_no_confidence_inflation(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    rows = [cue(1, "The train platform is closing"), cue(2, "It leaves from track nine", 2)]
    rows[1]["matches"]["face"] = {"text": "Private Person", "score": 1.0, "rank": 5}
    rows[1]["matches"]["voice"] = {"text": "Private Name", "score": 1.0, "rank": 9}

    async def predict(request, times):
        assert request == {
            "channel": "reranker",
            "query": "Which platform?",
            "passages": [r["excerpt"] for r in rows],
        }
        return [-6, 8]

    monkeypatch.setattr(rerank.local, "rank", predict)
    hits = await rerank.rerank("Which platform?", rows)
    assert hits[0]["id"] == "2"
    assert hits[0]["explanation"]["confidence"] == 1
    assert hits[0]["explanation"]["rerank"]["prior"] == 2
    assert hits[0]["explanation"]["rerank"]["logit"] == 8
    assert hits[0]["rank_score"] == 1 / 62


async def test_confidence_wins_over_rerank_score_and_includes_unscored_tail(monkeypatch):
    monkeypatch.setattr(rerank, "window_size", lambda: 3)
    monkeypatch.setattr(rerank.local, "enabled", lambda _: False)
    rows = [cue(1, "red ball"), cue(2, "blue", 5), cue(3, "red", 2), cue(4, "other", 6)]
    for hit, level in zip(rows, [0, 2, 2, 1], strict=True):
        hit["explanation"]["confidence"] = level
    hits = await rerank.rerank("red ball", rows, limit=1)
    assert [h["id"] for h in hits] == ["3", "2", "4", "1"]
    assert hits[0]["explanation"]["rerank"]["prior"] == 3
    assert "rerank" not in hits[2]["explanation"]


async def test_dedup_bounded_window_and_unknown_language(monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: True)
    calls = []

    async def predict(request, times):
        calls.append(request["passages"])
        return [1.0] * len(times)

    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [cue(i, "Red ball") for i in range(30)]
    rows[3]["language"] = "es"
    rows[3]["excerpt"] = "pelota roja"
    hits = await rerank.rerank("Red ball", rows)
    assert calls == [["Red ball"]]
    assert "rerank" not in hits[20]["explanation"]
    assert "logit" not in rows[3]["explanation"]["rerank"]
    await rerank.rerank("நிறம்", rows)
    await rerank.rerank("pelota", rows, language="es")
    assert len(calls) == 1


@pytest.mark.parametrize("failure", ["timeout", "missing", "invalid"])
async def test_safe_fallback_and_silent_footage(monkeypatch, failure):
    monkeypatch.setattr(rerank.local, "enabled", lambda _: failure != "missing")

    async def predict(request, times):
        if failure == "timeout":
            raise TimeoutError
        return [float("nan")] * len(times)

    monkeypatch.setattr(rerank.local, "rank", predict)
    rows = [cue(i, "The red car") for i in range(5)]
    rows.append(
        {
            "id": "silent",
            "rank_score": 1 / 80,
            "matches": {"frame": {"rank": 4, "score": 0.2}},
            "explanation": {},
        }
    )
    hits = await rerank.rerank("red car", rows, limit=2)
    assert hits[1]["id"] == "silent"
    assert len(hits) == 6 and all(h["explanation"]["rerank"]["method"] == "signals" for h in hits)
    assert await rerank.rerank("red car", []) == []


def test_joint_rerank_prefers_balanced_clauses_and_does_not_admit_failed_facet():
    source = SimpleNamespace(video_id="video", title="Sample")

    def entry(i, values):
        ms = i * 10000
        span = SimpleNamespace(
            id=i,
            version=1,
            appearance="A",
            turn="B",
            voice="River",
            face="Atlas",
            excerpt="strike",
            start_ms=ms,
            end_ms=ms + 4000,
        )
        return (source, ms, span, values)

    hits = ranked(
        [
            entry(1, [0.7, 0.7, 0.001]),
            entry(2, [0.6, 0.6, 0.6]),
            entry(3, [0.1, 0.1, 0.9]),
            entry(4, [0.8, 0.9, -0.2]),
        ],
        [("appearance", "green"), ("action", "bowling"), ("place", "stadium")],
        4,
    )
    assert len(hits) == 3
    assert hits[0]["frame_ms"] == 20000
    info = hits[0]["explanation"]["rerank"]
    assert info["weakest_rank"] == 2 and info["prior"] == 2
