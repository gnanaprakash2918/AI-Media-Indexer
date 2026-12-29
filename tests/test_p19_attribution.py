from indexer.media.attribution import verdict


def test_no_guess():
    kwargs = {
        "authorized": True,
        "enumerated": True,
        "sync_ms": 30,
        "coverage": 0.96,
        "overlap": False,
        "dubbed": False,
    }
    assert verdict([0.98, 0.4], **kwargs) == "visible"
    for scores in ([], [0.95, 0.96], [0.1]):
        assert verdict(scores, **kwargs) == "unknown"
    for key, value in {
        "authorized": False,
        "sync_ms": 120,
        "coverage": 0.94,
        "dubbed": True,
    }.items():
        assert verdict([0.99], **{**kwargs, key: value}) == "unknown"
    assert verdict([0.99], **{**kwargs, "overlap": True}) == "overlap"


def test_turn_needs_matching_source_review_clock_and_measured_coverage():
    from dataclasses import replace

    from indexer.media.attribution import Evidence, Turn, attribute

    turn = Turn("revision-a", 3, "voice-1", 1000, 2000, ("a", "b"))
    observations = ((1000, 1500), (1400, 1950))
    proof = Evidence(turn, (("a", 0.99, observations), ("b", 0.1, observations)), 5, 15)
    assert attribute(turn, proof, authorized=True) == ("visible", "a")
    assert attribute(turn, proof, authorized=False) == ("unknown", None)
    assert attribute(turn, None, authorized=True) == ("unknown", None)
    for invalid in [
        replace(proof, turn=replace(turn, revision="revision-b")),
        replace(proof, turn=replace(turn, epoch=4)),
        replace(proof, turn=replace(turn, voice="voice-2")),
        replace(proof, turn=replace(turn, start=999)),
        replace(proof, end_sync_ms=120),
        replace(proof, start_sync_ms=float("nan")),
        replace(proof, dubbed=True),
        replace(proof, faces=proof.faces[:1]),
        replace(proof, faces=(proof.faces[0], proof.faces[0])),
        replace(proof, faces=(proof.faces[0], ("b", 0.96, observations))),
        replace(proof, faces=(proof.faces[0], ("b", 0.1, ((1000, 1500), (1000, 1500))))),
        replace(proof, faces=(proof.faces[0], ("b", 0.1, ((900, 2000),)))),
    ]:
        assert attribute(turn, invalid, authorized=True) == ("unknown", None)
    assert attribute(turn, replace(proof, overlap=True), authorized=True) == ("overlap", None)
    narrator = replace(turn, candidates=())
    off = replace(proof, turn=narrator, faces=(), offscreen=True)
    assert attribute(narrator, off, authorized=True) == ("offscreen", None)
    assert attribute(narrator, replace(off, offscreen=False), authorized=True) == ("unknown", None)
