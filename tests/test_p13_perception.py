import pytest

from indexer.providers.caption import validate_caption
from indexer.providers.ocr import changed, source_point


def test_ocr_revisits_indexed_ticks_without_delaying_periodic_checks(tmp_path, monkeypatch):
    import subprocess

    from indexer.providers.ocr import screen_spans
    from tools import local_ocr

    path = tmp_path / "digits.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=160x90:r=30:d=1,drawbox=x=20:y=20:w=20:h=20:color=white:t=fill:enable='eq(n,2)'",
            "-c:v",
            "libx264",
            path,
        ],
        check=True,
    )

    def read(pixels):
        if pixels.max() < 128:
            return [], None
        return [([[20, 20], [40, 20], [40, 40], [20, 40]], "60", 0.9)], None

    monkeypatch.setattr(local_ocr, "recognizer", lambda: read)
    samples = local_ocr.read(path, 0, 1000, indexed=[66])
    assert [pts * n * 1000 // d for pts, _, n, d, *_ in samples] == [0, 66, 500]
    rows = screen_spans(samples, 0, 1000)
    assert [(r["start_ms"], r["label"]) for r in rows] == [(66, "60")]


def test_rotation():
    assert source_point((0.7, 0.2), 90) == pytest.approx((0.2, 0.3))
    assert changed(b"GO", b"60")
    with pytest.raises(ValueError):
        validate_caption(["bad"], "Mira", {"frame"}, set())


def test_screen_text_intervals_preserve_repeat_changes_and_rotation():
    from indexer.providers.ocr import screen_spans

    polygon = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.2], [0.1, 0.2]]

    def sample(pts, label):
        return [pts, 1, 1, 25, 90, [[polygon, label, 0.91]] if label else []]

    rows = screen_spans(
        [sample(0, "GO"), sample(12, "GO"), sample(13, "60"), sample(24, ""), sample(30, "GO")],
        0,
        2000,
    )
    assert [r["label"] for r in rows] == ["GO", "60", "GO"]
    assert [(r["start_ms"], r["end_ms"]) for r in rows] == [(0, 520), (520, 560), (1200, 1240)]
    assert [d["pts"] for d in rows[0]["detections"]] == [0, 12]
    assert rows[0]["detections"][0]["box"]["source_polygon"][0] == pytest.approx([0.1, 0.9])
    for bad in [[sample(12, "a"), sample(11, "a")], [sample(50, "a")], [sample(0, "a" * 513)]]:
        with pytest.raises(ValueError):
            screen_spans(bad, 0, 2000)


def test_ocr_query_is_separate_from_speech():
    from indexer.api.routes.tracks import track_query

    assert track_query("screen text") == ("ocr", None, "")
    assert track_query("screen text with NO ENTRY") == ("ocr", "NO ENTRY", "")
    assert track_query('screen text with "stop"') == ("ocr", "stop", "")
    assert track_query("voice 1 saying train") == ("voice", 1, "train")


def test_ocr_retrieval_needs_same_recording_and_observed_frame():
    from indexer.search.moments import combine

    rows = combine(
        [
            ("one", "A", 3000, [], [(0, 0.1), (1000, 0.9)], []),
            ("two", "B", 3000, [], [(0, 1.0)], []),
        ],
        screen=[
            {
                "video_id": "one",
                "label": "TRAIN",
                "confidence": 0.9,
                "start_ms": 0,
                "end_ms": 1800,
                "fragment_id": "a",
            }
        ],
    )
    assert rows[0]["video_id"] == "one"
    assert rows[0]["matches"]["frame"]["at"] == 0
    assert rows[0]["matches"]["ocr"]["text"] == "TRAIN"
    assert all("ocr" not in row["matches"] for row in rows[1:])
