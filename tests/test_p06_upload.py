import pytest
from fastapi import HTTPException

from indexer.api.routes.uploads import byte_range
from indexer.media.probe import probe
from tools.make_fixture import make


def test_probe(tmp_path):
    make(tmp_path)
    media = tmp_path / "lantern.mp4"
    info = probe(media)
    assert info["duration_ms"] == 14000
    assert len(info["streams"]) == 1
    assert info["streams"][0]["width"] == 320
    with pytest.raises(FileExistsError):
        make(tmp_path)
    assert byte_range("bytes=2-4", 6) == (2, 5)
    assert byte_range("bytes=-2", 6) == (4, 6)
    with pytest.raises(HTTPException):
        byte_range("bytes=7-", 6)
