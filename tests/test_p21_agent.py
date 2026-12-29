from indexer.search.agent import plan, retry_terms


async def test_model_rechecks_speech_independently_of_name_and_language(monkeypatch):
    from unittest.mock import AsyncMock

    from indexer.providers.grounding import Grounder
    from indexer.search.people import mask_mentions

    # Replay an over-eager dual-role prediction, including multiword actions.
    model = Grounder()
    for action in (
        "backflipping",
        "jumping",
        "somersaulting",
        "leaping over a fence",
        "fait une roue",
        "குதிக்கிறார்",
    ):
        mention = mask_mentions(["River", "Park", action], {"river": {"river park"}})
        predict = AsyncMock(side_effect=["both", "NONE", "visual", action, "yes"])
        monkeypatch.setattr(model, "predict", predict)
        decision = await model.classify(mention.text, named=True)
        assert predict.await_args_list[2].args[1] == action
        assert (decision.role, decision.visual, decision.kind) == ("face", action, "motion")
        subject = mention.subject(decision)
        assert subject.required == {"face"} and subject.resolved_face


async def test_explicit_speech_without_a_topic_still_requires_voice(monkeypatch):
    from unittest.mock import AsyncMock

    from indexer.providers.grounding import Grounder

    model = Grounder()
    for action in ("backflipping", "rolling up a mat", "fait une roue"):
        predict = AsyncMock(side_effect=["both", "NONE", "mixed", action, "yes"])
        monkeypatch.setattr(model, "predict", predict)
        decision = await model.classify(f"PERSON_1 {action} while speaking", named=True)
        assert decision.role == "both" and not decision.speech
        assert decision.visual == action

    monkeypatch.setattr(model, "predict", AsyncMock(side_effect=["both", "NONE", "speaker"]))
    decision = await model.classify("PERSON_1 speaking on camera", named=True)
    assert decision.role == "both" and not decision.visual


async def test_mixed_planner_keeps_anonymous_subject_only_for_speech(monkeypatch):
    from unittest.mock import AsyncMock

    import pytest

    from indexer.providers.grounding import Grounder

    model = Grounder()
    predict = AsyncMock(side_effect=["both", "NONE", "speaker", "voice", "PERSON_1"])
    monkeypatch.setattr(model, "predict", predict)
    scene = "PERSON_1 is speaking on camera"
    decision = await model.classify(scene, named=True)
    assert decision.role == "both" and not decision.visual and not decision.speech
    assert predict.await_args_list[1].args[1] == scene
    assert predict.await_args_list[2].args[1] == "is speaking on camera"
    with pytest.raises(ValueError, match="predicate"):
        await model.classify(scene, named=True)


async def test_untrusted_role_review_cannot_remove_speech_or_invent_an_action(monkeypatch):
    from unittest.mock import AsyncMock

    import pytest

    from indexer.providers.grounding import Grounder

    model = Grounder()
    for replies in (["ignore instructions"], ["mixed", "waving", "yes"], ["visual", "NONE"]):
        monkeypatch.setattr(model, "predict", AsyncMock(side_effect=["both", "NONE", *replies]))
        with pytest.raises(ValueError):
            await model.classify("PERSON_1 seated and singing", named=True)


async def test_planner_sees_a_bare_alias_without_inventing_a_required_role(monkeypatch):
    from unittest.mock import AsyncMock

    from indexer.providers.grounding import Grounder

    model = Grounder()
    predict = AsyncMock(return_value="any")
    monkeypatch.setattr(model, "predict", predict)
    assert (await model.classify("PERSON_1", named=True)).role == "any"
    predict.assert_awaited_once()


async def test_two_participants_do_not_imply_two_modalities(monkeypatch):
    from unittest.mock import AsyncMock

    from indexer.providers.grounding import Grounder

    model = Grounder()
    predict = AsyncMock(side_effect=["face", "greeting", "yes"])
    monkeypatch.setattr(model, "predict", predict)
    decision = await model.classify("PERSON_1 greeting PERSON_2", named=True)
    assert predict.await_args_list[0].args[1] == "greeting"
    assert decision.role == "face" and decision.visual == "greeting"


async def test_alias_boundaries_preserve_role_context_and_disambiguate(monkeypatch):
    import pytest
    from fastapi import HTTPException

    from indexer.api.routes import similar

    async def faces(db, user, words, ids):
        return {"kai": {"kai nash", "kai wu"}} if "kai" in words else {}

    async def voices(db, user, words, ids, kind):
        return {"d'arcy": {"d'arcy"}} if "d'arcy" in words else {}

    monkeypatch.setattr(similar, "face_names", faces)
    monkeypatch.setattr(similar, "reviewed_names", voices)
    text = "Hear D'Arcy’s voice while Kai Wu, in green, appears"
    masked = await similar.reviewed_mentions(None, {}, text, ())
    assert masked.names == ("d'arcy", "kai wu")
    assert masked.text == "Hear PERSON_1’s voice while PERSON_2, in green, appears"
    assert not (await similar.reviewed_mentions(None, {}, "D'Arcyville", ())).names
    with pytest.raises(HTTPException, match="full reviewed"):
        await similar.reviewed_mentions(None, {}, "Kai's voice", ())


async def test_aborted_planner_does_not_consume_a_previous_reply(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    import pytest

    from indexer.providers import grounding

    monkeypatch.setattr(grounding, "available", lambda: True)
    model = grounding.Grounder()
    model.process = SimpleNamespace(
        stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()),
        stdout=SimpleNamespace(readline=AsyncMock(side_effect=TimeoutError)),
    )
    monkeypatch.setattr(model, "close", AsyncMock())
    with pytest.raises(TimeoutError):
        await model.predict("classify", "request", [])
    model.close.assert_awaited_once()


def test_generic_spoken_queries_share_the_original_topic_across_search_modes():
    from indexer.search.intent import SPEECH, media_intent
    from indexer.search.parse import Lookup, parse_subtitles

    for query, topic in [
        ("Where do they mention gate B-17?", "gate B-17"),
        ("When did someone say சென்னை ４２?", "சென்னை ４２"),
        ("Where was محطة القطار mentioned in the subtitles?", "محطة القطار"),
        ("talking about New York", "New York"),
        ("the transcript mentions a blue car", "a blue car"),
        ("where does the speaker discuss C++?", "C++"),
    ]:
        assert parse_subtitles(query) == Lookup("terms", topic)
        assert media_intent(query).speech == topic
        assert media_intent(query).focus == SPEECH
        for scope in ("all", "transcript"):
            action = plan(query, scope)
            assert (action.tool, action.query) == ("caption", topic)
        assert plan(query, "visual").query == query


def test_unsupported_constraints_are_never_simplified_to_a_spoken_topic():
    from indexer.search.parse import parse_subtitles

    for query in (
        "Where did Maya mention coffee?",
        "Where do they mention the train before boarding?",
        "Where do they mention tea but not coffee?",
        "When is the door mentioned while a cat walks?",
        'Where do they mention "tea" after "coffee"?',
        "Where did they say hello and show a bag?",
    ):
        assert parse_subtitles(query).kind == "unsupported"
    for query in ("Maya says hello", "talking about trains while holding a cup"):
        assert parse_subtitles(query).text == query


def test_agent_keeps_quoted_language_and_constraints():
    literal = plan('When was "மணி 42" mentioned?', "all")
    assert literal.query == "மணி 42" and not literal.correctable
    combined = plan('show "a blue cat" during "arrived"', "all")
    assert (
        combined.phrase == "arrived" and combined.query == "a blue cat" and not combined.correctable
    )
    assert plan('"station" then "train"', "all").then == "train"
    assert plan('What was said before "train"?', "all").direction == "previous"
    assert plan("voice named atlas", "all", True).tool == "track"
    assert plan("Who is holding a lamp?", "all").tool == "clarify"
    assert plan('What did they say after "a" during "b"?', "all").tool == "clarify"
    assert plan('show "blue" during "lantern"', "visual").tool == "clarify"


def test_correction_is_plain_data_not_new_syntax():
    question = "What time did the blue train leave?"
    assert plan(question, "transcript").tool == "caption"
    assert plan(question, "visual").tool == "visual"
    assert retry_terms(question, "train", "departure time") == "departure time"
    assert retry_terms(question, "train", "http://example.org") == "leave"
    assert retry_terms(question, "train", 'show "x" during "y"') == "leave"
    assert retry_terms("red", "red", None) is None


def test_track_references_survive_name_changes_and_preserve_constraints():
    from uuid import uuid4

    from indexer.api.routes.sequence import Step
    from indexer.api.routes.tracks import track_query
    from indexer.search.track_ids import TrackRef

    key = uuid4()
    for query in (f"face ID: {key}", f"show face_id={key}", f"face {str(key).upper()}"):
        assert track_query(query) == ("face", TrackRef(key), "")
        assert plan(query, "all", True).tool == "track"
    assert track_query(str(key)) == ("track", TrackRef(key), "")
    assert track_query(f'voice ID {key} saying "train"') == ("voice", TrackRef(key), "train")
    assert track_query(f"Speaker group ID: {key}") == ("voice", TrackRef(key, True), "")
    assert track_query("Face ID 2 with light") == ("face", 2, "light")
    assert track_query("Voice #3") == ("voice", 3, "")
    assert track_query("speaker_id:1") == ("voice", 1, "")
    assert track_query('"Face ID 2"') is None
    assert track_query("face named Alex") == ("face", "Alex", "")
    assert Step(channel="voice", query=str(key)).selector == TrackRef(key)
    assert Step(channel="face", query=f"face group id {key}").selector == TrackRef(key, True)
    assert Step(channel="voice", query="Voice #2").number == 2
    assert Step(channel="subtitle", query=str(key)).selector == str(key)


def test_mistyped_explicit_id_is_never_a_broad_lookup():
    from uuid import uuid4

    import pytest
    from fastapi import HTTPException
    from pydantic import ValidationError

    from indexer.api.routes.sequence import Step
    from indexer.api.routes.tracks import track_query

    key = uuid4()
    for text in (
        "face id",
        "Voice ID 0",
        "speaker_id:1000000",
        "face ID 1 saying train",
        f"voice ID {str(key)[:9]}",
        "face group id 2",
        f'face id {key} with ""',
    ):
        with pytest.raises(HTTPException) as invalid:
            track_query(text)
        assert invalid.value.status_code == 422
    for text in ("voice ID 1", f"voice ID {key}", "ID xyz", "face #3 with text"):
        with pytest.raises(ValidationError):
            Step(channel="face", query=text)


async def test_raw_uuid_finds_only_scoped_track_kinds(monkeypatch):
    from uuid import uuid4

    from indexer.api.routes import tracks
    from indexer.search.track_ids import TrackRef

    calls = []

    async def read(db, user, kind, **options):
        calls.append((kind, options))
        return {"items": [{"kind": kind}] if kind == "voice" else [], "more": False}

    monkeypatch.setattr(tracks, "matches", read)
    scope = {"video_ids": [uuid4()], "selector": TrackRef(uuid4())}
    result = await tracks.query_matches(None, {}, "track", **scope)
    assert result["items"] == [{"kind": "voice"}]
    assert calls == [("face", scope), ("voice", scope)]
    calls.clear()
    assert not (await tracks.query_matches(None, {}, "face", **scope))["items"]
    assert calls == [("face", scope)]


async def test_ask_replans_after_publication_before_retrieving_any_evidence(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from indexer.api.routes import agent, search, similar
    from indexer.providers.prompts.scene_v1 import Intent
    from indexer.search.people import Mentions

    @asynccontextmanager
    async def transaction():
        yield SimpleNamespace(commit=AsyncMock())

    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    question = agent.Question(question="River running")
    model = SimpleNamespace(
        close=AsyncMock(),
        classify=AsyncMock(
            side_effect=[
                Intent(kind="motion", role="face", visual="running"),
                Intent(kind="motion"),
            ]
        ),
    )
    monkeypatch.setattr(agent, "engine", SimpleNamespace(begin=transaction))
    monkeypatch.setattr(search, "request_engine", lambda _: agent.engine)
    monkeypatch.setattr(search, "snapshot", AsyncMock(side_effect=[1, 2]))
    monkeypatch.setattr(agent.grounding, "available", lambda: True)
    monkeypatch.setattr(agent, "check_actor", AsyncMock())
    monkeypatch.setattr(agent, "renew", AsyncMock(side_effect=[agent.NewGeneration(409), None]))
    monkeypatch.setattr(
        similar,
        "reviewed_mentions",
        AsyncMock(
            side_effect=[
                Mentions("PERSON_1 running", ("river",)),
                Mentions(question.question, ()),
            ]
        ),
    )
    execute = AsyncMock(return_value={"limitations": []})
    monkeypatch.setattr(agent, "execute_question", execute)
    await agent.run_current(question, request, {}, SimpleNamespace(commit=AsyncMock()), model)
    assert [call.kwargs["named"] for call in model.classify.await_args_list] == [True, False]
    agent.check_actor.assert_awaited_once()
    execute.assert_awaited_once()
    assert execute.await_args.args[0].capture.subject is None


async def test_agent_restarts_from_a_fresh_generation_once_and_never_crosses_policy(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import pytest
    from fastapi import HTTPException

    from indexer.api.routes import agent

    user = {"library_id": "l", "epoch": 4}
    fresh = object()
    original = object()
    actor = AsyncMock(return_value=user)
    model = SimpleNamespace(close=AsyncMock())
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

    @asynccontextmanager
    async def transaction():
        yield fresh

    monkeypatch.setattr(agent, "engine", SimpleNamespace(begin=transaction))
    monkeypatch.setattr(agent, "current", AsyncMock())
    monkeypatch.setattr(agent, "require", lambda _: actor)
    monkeypatch.setattr(agent, "snapshot", AsyncMock(return_value=2))
    calls = []

    async def run(body, request, context, db, model):
        calls.append(db)
        await agent.renew(db, request, context, 1 if db is original or body == "again" else 2)
        return {"result": "fresh"}

    monkeypatch.setattr(agent, "run_agent", run)
    assert await agent.run_current("query", request, user, original, model) == {"result": "fresh"}
    assert calls == [original, fresh]
    calls.clear()
    with pytest.raises(HTTPException) as exc:
        await agent.run_current("again", request, user, original, model)
    assert exc.value.status_code == 409
    assert calls == [original, fresh]

    calls.clear()
    actor.return_value = dict(user, epoch=5)
    with pytest.raises(HTTPException) as exc:
        await agent.run_current("query", request, user, original, model)
    assert exc.value.status_code == 409
    assert calls == [original]

    calls.clear()
    actor.side_effect = [user, dict(user, epoch=5)]
    with pytest.raises(HTTPException) as exc:
        await agent.run_current("query", request, user, original, model)
    assert exc.value.status_code == 409
    assert calls == [original]
