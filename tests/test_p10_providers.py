import asyncio

import pytest

from indexer.providers.registry import Context, Pool, checked


async def test_expired_requests_never_start_inference():
    calls = []

    class Immediate:
        async def infer(self, batch, ctx):
            calls.append(ctx.trace_id)
            yield "item", "result"

    now = asyncio.get_running_loop().time()
    context = Context(
        tenant_id="tenant",
        library_id="library",
        epoch=1,
        purpose="search",
        trace_id="expired",
        deadline=now - 1,
        max_bytes=4,
    )
    with pytest.raises(TimeoutError):
        await checked(Immediate(), {"item": b"data"}, context)
    assert calls == []
    current = context.model_copy(update={"trace_id": "active", "deadline": now + 60})
    assert await checked(Immediate(), {"item": b"data"}, current) == {"item": "result"}
    assert calls == ["active"]


async def test_lazy():
    pool = Pool()
    calls = []

    async def load():
        calls.append(1)
        await asyncio.sleep(0.01)
        return object()

    with pytest.raises(PermissionError):
        await pool.get("image", load, authorized=False, needed=True)
    assert await pool.get("asr", load, authorized=True, needed=False) is None
    assert not calls
    owners = await asyncio.gather(
        *(pool.get("model", load, authorized=True, needed=True) for _ in range(100))
    )
    assert len(set(owners)) == len(calls) == 1


def test_model_artifact_integrity(tmp_path):
    import hashlib

    from tools.weights import verify

    asset = tmp_path / "weights"
    asset.write_bytes(b"public")
    for oid in (
        hashlib.sha1(b"blob 6\0public", usedforsecurity=False).hexdigest(),
        hashlib.sha256(b"public").hexdigest(),
    ):
        assert verify(asset, {"oid": oid, "size": 6})
        assert not verify(asset, {"oid": oid, "size": 7})
        assert not verify(asset, {"oid": "0" * len(oid), "size": 6})


def test_public_lock_separates_code_and_weights():
    import json

    from tools.weights import LOCK

    config = json.loads(LOCK.read_bytes())
    for row in config.values():
        assert len(row["revision"]) == 40 and row["license"] in ("apache-2.0", "mit")
        for key, item in row["files"].items():
            assert (
                ".." not in key
                and not key.startswith(("/", "\\"))
                and not key.endswith((".py", ".dll", ".exe"))
            )
            if item["size"] > 100_000_000:
                assert len(item["oid"]) == 64


async def test_local_capabilities_are_current_and_scoped(monkeypatch):
    from indexer.api.routes.session import capabilities
    from indexer.db.session import settings
    from indexer.policy import tracks
    from indexer.providers import grounding, local, mask
    from indexer.providers.capabilities import inspect_profile

    monkeypatch.setattr(settings, "auth_mode", "local")
    monkeypatch.setattr(settings, "object_backend", "local")
    monkeypatch.setattr(local, "enabled", lambda channel: True)
    monkeypatch.setattr(local, "speech_enabled", lambda: True)
    monkeypatch.setattr(mask, "installed", lambda: True)
    monkeypatch.setattr(grounding, "available", lambda: True)
    monkeypatch.setattr(tracks, "installed", lambda kind: kind == "face")
    actor = {"role": "reviewer", "epoch": 0}
    channels = (await capabilities(actor))["channels"]
    assert channels == [
        "subtitle",
        "speech",
        "frame",
        "text_index",
        "reranker",
        "face",
        "scene",
        "rag",
        "mask",
    ]
    assert inspect_profile("fixture", settings.model_root)[0] == channels
    monkeypatch.setattr(local, "enabled", lambda channel: channel == "image")
    monkeypatch.setattr(grounding, "available", lambda: False)
    assert (await capabilities(actor))["channels"] == [
        "subtitle",
        "speech",
        "frame",
        "face",
        "scene",
        "mask",
    ]
    monkeypatch.setattr(settings, "auth_mode", "fixture")
    assert (await capabilities(actor))["channels"] == ["subtitle"]


def test_new_local_studio_enables_installed_encoders_unless_explicitly_disabled(monkeypatch):
    from indexer.db.session import Settings

    monkeypatch.delenv("LOCAL_RETRIEVAL", raising=False)
    assert Settings(_env_file=None, profile="fixture", auth_mode="local").local_retrieval is True
    assert not Settings(_env_file=None, profile="fixture", auth_mode="fixture").local_retrieval
    monkeypatch.setenv("LOCAL_RETRIEVAL", "false")
    assert not Settings(_env_file=None, profile="fixture", auth_mode="local").local_retrieval


def test_offline_audit_checks_resumed_long_media_without_claiming_live_coverage():
    from tools.provider_checks import coverage

    result = coverage(432_000_000)
    assert result == {
        "duration_ms": 432_000_000,
        "cores": 720,
        "clip_windows": 215999,
        "resume_points": 721,
        "max_read_ms": 610000,
    }
    tail = coverage(600_001)
    assert tail["cores"] == 2 and tail["clip_windows"] == 300
    with pytest.raises(ValueError):
        coverage(0)


def test_offline_audit_fails_closed_on_unavailable_or_failed_adapters(tmp_path):
    import sys

    from tools.provider_checks import check

    assert check(tmp_path / "missing", "tools.absent", 2)["state"] == "unavailable"
    assert check(sys.executable, "tools.missing_adapter", 10)["state"] == "failed"
