import io
from uuid import uuid4

import pytest

from indexer.db.session import settings
from indexer.storage.base import check_range
from indexer.storage.local import Local
from indexer.storage.s3 import S3


def test_storage(tmp_path):
    with pytest.raises(ValueError):
        Local(tmp_path).stat("../outside")
    with pytest.raises(ValueError):
        Local(tmp_path).delete_derivative("source/" + "a" * 32)
    for store in [Local(tmp_path), S3(settings)]:
        key = store.put_staged(io.BytesIO(b"abcdef"))
        final = store.promote(key)
        size, etag = store.stat(final)
        assert store.exists(final) and size == 6
        assert store.read_range(final, 2, 4, etag) == b"cd"
        with pytest.raises(ValueError):
            store.read_range(final, 2, 4, "stale")
        store.delete_derivative(final)
        assert not store.exists(final)
    with pytest.raises(ValueError):
        check_range(0, 2, 6, 6, "bytes 0-5/6")


def test_wrong_dimension():
    from qdrant_client import QdrantClient, models

    client = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
    name = "test_" + uuid4().hex
    client.create_collection(
        name, vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
    )
    try:
        client.upsert(name, [models.PointStruct(id=1, vector=[1.0, 0.0, 0.0])], wait=True)
        with pytest.raises(Exception, match="dimension"):
            client.upsert(name, [models.PointStruct(id=2, vector=[1.0, 0.0])], wait=True)
        assert client.count(name).count == 1
    finally:
        client.delete_collection(name)


def test_readiness(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from indexer.api.main import app

    monkeypatch.setattr(settings, "auth_mode", "fixture")
    with TestClient(app) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["channels"] == ["subtitle"]
        monkeypatch.setattr(settings, "media_root", tmp_path / "missing")
        assert client.get("/health/ready").status_code == 503


def test_capabilities(tmp_path):
    import hashlib

    from indexer.providers.capabilities import capabilities
    from indexer.providers.registry import Manifest

    config = {"required_if_present": ["speech"], "optional": ["image"]}
    with pytest.raises(ValueError, match="speech"):
        capabilities(config, tmp_path, {})
    blob = b"synthetic weights"
    (tmp_path / "weights").write_bytes(blob)
    manifest = Manifest(
        provider="speech-test",
        immutable_revision="v1",
        tokenizer_revision="v1",
        processor_revision="v1",
        repo_or_local_id="weights",
        artifact_digest=hashlib.sha256(blob).hexdigest(),
        dtype="float32",
        dimensions=None,
        metric=None,
        sample_rate=16000,
        language_tasks=("en",),
        license_ref="test-only",
        supported_devices=("cpu",),
        batch_cap=1,
        memory_limit=128,
        max_latency_ms=1000,
        calibration_id="test-only",
    )
    (tmp_path / "speech.json").write_text(manifest.model_dump_json())
    with pytest.raises(ValueError, match="speech"):
        capabilities(config, tmp_path, {})
    installed = {"speech": manifest}
    assert capabilities(config, tmp_path, installed) == (["speech"], ["image"])
    (tmp_path / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="speech"):
        capabilities(config, tmp_path, installed)


def test_spanned_object(tmp_path):
    data = bytes(range(256)) * 40961
    for store in (Local(tmp_path), S3(settings)):
        key = store.promote(store.put_staged(io.BytesIO(data)))
        try:
            size, version = store.stat(key)
            boundary = 8 * 1024**2
            assert size == len(data)
            assert (
                store.read_range(key, boundary - 19, boundary + 51, version)
                == data[boundary - 19 : boundary + 51]
            )
        finally:
            store.delete_derivative(key)
