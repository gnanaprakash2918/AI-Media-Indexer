from tools.release import allowed, state


def test_open_gate():
    assert state({"P00": {"state": "verified"}}) == "candidate"
    assert not any(
        allowed(p)
        for p in [".env", "data/movie.mp4", "models/weights.bin", ".local/secrets", "apps/web/.env"]
    )
    assert allowed("uv.lock") and allowed("tests/test_p39_candidate.py")


def test_source_only_and_complete():
    for p in (
        "src/../.env",
        "apps/web/.env.local",
        "docs/private.json",
        "src/models/raw.bin",
        "apps/web/dist/private.js",
        ".local/log.json",
        "tests/users.db",
        "docs/old.key",
        "/README.md",
        "src/indexer/.auth.txt",
    ):
        assert not allowed(p)
    assert allowed("apps/web/public/platform.svg")
    assert allowed(".env.example")
    phases = {
        f"P{i:02}": {"state": "verified", "blocked_by": [], "checks": [{"exit": 0}]}
        for i in range(40)
    }
    assert state(phases) == "ready_for_review"
    phases["P12"]["blocked_by"] = ["provider"]
    assert state(phases) == "candidate"
