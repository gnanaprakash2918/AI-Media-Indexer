from __future__ import annotations

import pytest

from packages.core.config import ModelManifest, Settings
from packages.core.domain import NamedEntityBox, NormBox, TimeSpanMs
from packages.core.storage import LocalObjectStore


def test_settings_rejects_fp16() -> None:
    with pytest.raises(ValueError, match="bfloat16 or float32"):
        Settings(embedding_dtype="fp16")


def test_manifest_hash_deterministic() -> None:
    s1 = Settings(vllm_model="google/gemma-4-12b", embedding_dim=768)
    s2 = Settings(vllm_model="google/gemma-4-4b", embedding_dim=768)
    m1 = ModelManifest.from_settings(s1)
    m2 = ModelManifest.from_settings(s2)
    assert m1.manifest_hash() == ModelManifest.from_settings(s1).manifest_hash()
    assert m1.manifest_hash() != m2.manifest_hash()


def test_domain_models() -> None:
    span = TimeSpanMs(start_ms=1000, end_ms=2500)
    assert span.duration_ms == 1500
    box = NormBox(x1=0.1, y1=0.2, x2=0.5, y2=0.8)
    entity = NamedEntityBox(track_id="t1", name="Alice", box=box)
    assert entity.color == "#ef4444"


@pytest.mark.asyncio
async def test_local_object_store(tmp_path) -> None:
    store = LocalObjectStore(tmp_path)
    await store.put_bytes("videos/demo/thumb.webp", b"webp-bytes")
    assert await store.exists("videos/demo/thumb.webp")
    assert await store.get_bytes("videos/demo/thumb.webp") == b"webp-bytes"
    with pytest.raises(ValueError, match="Unsafe object key"):
        await store.get_bytes("../escape.txt")
