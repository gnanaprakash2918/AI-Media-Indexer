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
