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


def test_late_packet_expires_before_newer_packet_even_when_it_arrived_second():
    ring = Replay(max_bytes=3)
    assert ring.accept("a", 2, 2000, b"a")
    assert ring.accept("a", 1, 0, b"b")
    assert ring.accept("a", 3, 30001, b"c")
    assert set(ring.ring) == {("a", 2), ("a", 3)}
    assert ring.bytes == 2 and not ring.gap


def test_capacity_keeps_newer_packets_and_preserves_equal_time_arrival_order():
    ring = Replay(max_bytes=2)
    assert ring.accept(1, 1, 2000, b"a")
    assert ring.accept("restart", 1, 2000, b"b")
    assert not ring.accept(1, 0, 1000, b"c")
    assert ring.gap and ring.bytes == 2
    assert ring.accept(1, 2, 3000, b"d")
    assert set(ring.ring) == {("restart", 1), (1, 2)}
    assert not ring.accept(1, 3, 3000, b"")
    assert ring.bytes == len(ring.ring) == 2
