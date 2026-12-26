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
