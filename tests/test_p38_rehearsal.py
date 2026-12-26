import pytest

from tools.rehearse import qualify


def test_no_shortcut():
    with pytest.raises(ValueError):
        qualify({"duration_ms": 432000000, "synthetic": True})
    with pytest.raises(ValueError):
        qualify({"duration_ms": 14000, "synthetic": False})


def test_replay_checks_scope_and_privacy():
    from tools.canary import compare

    metrics = {
        "replay_digest": "0" * 64,
        "quality": 0.9,
        "p99_ms": 300,
        "cost": 1.0,
        "total_bytes": 1024,
        "leaks": 0,
        "wrong_sources": 0,
        "lost_cores": 0,
        "skipped": 0,
        "rollback_verified": True,
    }
    assert compare(metrics, metrics) == []
    assert compare(metrics, dict(metrics, leaks=1, p99_ms=301)) == ["leaks", "p99_ms"]
    assert compare(metrics, dict(metrics, quality=0.89, total_bytes=1025)) == [
        "quality",
        "total_bytes",
    ]
    with pytest.raises(ValueError):
        compare(metrics, dict(metrics, replay_digest="a" * 64))
    with pytest.raises(ValueError):
        compare(metrics, dict(metrics, cost=float("nan")))


def test_resume_comparison_covers_each_core():
    from tools.rehearse import compare_cores

    whole = ["0" * 64] * 720
    compare_cores(whole, whole)
    for other in (whole[:-1], whole[:-1] + ["a" * 64]):
        with pytest.raises(ValueError):
            compare_cores(whole, other)
