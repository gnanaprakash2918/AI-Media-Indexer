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


def test_gap_notices_distinguish_pressure_and_missing_or_late_packets():
    gaps = []
    ring = Replay(max_bytes=2, on_gap=lambda *event: gaps.append(event))
    assert ring.accept("a", 1, 0, b"aa")
    assert ring.accept("b", 1, 2500, b"b")
    assert not ring.accept("a", 2, 200, b"c")
    assert not ring.accept("a", 3, 3000, b"")
    assert not ring.accept("a", 4, 3500, b"123")
    assert gaps == [
        (("a", 1), 0, "capacity"),
        (("a", 2), 200, "late"),
        (("a", 3), 3000, "empty"),
        (("a", 4), 3500, "oversize"),
    ]


async def test_generated_report_uses_paced_file_and_verified_repair(tmp_path, monkeypatch):
    from indexer.media import live
    from tools import replay_report

    now = 0.0

    async def advance(delay):
        nonlocal now
        now += delay

    from types import SimpleNamespace

    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live, "asyncio", SimpleNamespace(sleep=advance))
    monkeypatch.setattr(replay_report, "time", clock)
    path = tmp_path / "replay.mkv"
    replay_report.generate(path)
    for speed in (1, 2, 4):
        report = await replay_report.run(path, speed)
        assert report["packets"] == 24
        assert report["max_capture_lag_ms"] == 0
        assert report["losses"] == [
            {"continuity": 0, "start_ms": 0, "end_ms": 1500, "reason": "capacity"},
            {"continuity": 0, "start_ms": 2000, "end_ms": 2250, "reason": "late"},
        ]
        assert report["reviewed_watermark_ms"] == 3000
        assert report["intact_prefix_ms"] == 0
        assert report["after_capacity_replay_ms"] == 2000
        assert report["after_full_replay_ms"] == 3000
        assert report["peak_buffer_bytes"] <= report["budget_bytes"]
    assert round(now * 1000) == round(5750 * 1.75)
