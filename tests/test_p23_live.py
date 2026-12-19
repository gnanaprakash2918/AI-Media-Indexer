from indexer.media.live import Replay


def test_live():
    ring = Replay(max_bytes=4)
    assert ring.accept(1, 1, 0, b"aa")
    assert not ring.accept(1, 1, 0, b"aa")
    assert ring.accept(1, 2, 0, b"aa")
    assert ring.accept(1, 3, 3000, b"aa")
    assert ring.bytes == 4 and ring.gap
    assert ring.watermark(500) == 500
    assert ring.watermark(None) is None
    assert ring.watermark(9999) == 1000
