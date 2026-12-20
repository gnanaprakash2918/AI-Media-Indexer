import itertools

import numpy as np
import pytest

from indexer.media.masks import decode, encode, pieces, protect


def test_masks():
    windows = list(pieces(range(240), 240))
    assert max(map(len, windows)) <= 120 and windows[-1][-1] == 239
    mask = np.eye(20, dtype=bool)
    assert np.array_equal(decode(encode(mask)), mask)
    with pytest.raises(PermissionError):
        protect([True, None, True], 3, True)


def test_native_bounds_and_mask_prompt():
    from pydantic import ValidationError

    from indexer.api.routes.masks import Prompt
    from indexer.api.routes.tracks import track_query
    from indexer.worker.stages.mask import validate
    from tools.local_mask import encode

    params = {
        "at_ms": 400,
        "duration_ms": 1000,
        "box": [0.1, 0.3, 0.9, 0.7],
        "points": [[0.4, 0.6, 1]],
        "decision": "reviewed_local_nonpersonal",
        "label": "Ball",
    }
    body = Prompt(**params)
    for invalid in [
        {"box": [1, 0, 0, 1]},
        {"duration_ms": 5001},
        {"points": [[-1, 0, 0]]},
        {"points": [[0, 0, 4]]},
        {"label": " "},
    ]:
        with pytest.raises(ValidationError):
            Prompt(**{**params, **invalid})
    assert track_query("objects") == ("mask", None, "")
    assert track_query("scene 2") == ("scene", 2, "")
    png = encode(np.eye(4, dtype=bool))
    frame = {"pts": "36", "at": 400, "end": 440, "png": png, "box": body.box}
    data = {"tb": [1, 90], "reason": "end", "frames": [frame]}
    assert len(validate(data, params | {"reverse": False}, 450)) == 1
    for invalid in [[], [frame] * 121, [frame, frame], [dict(frame, pts="999")]]:
        with pytest.raises(ValueError):
            validate(dict(data, frames=invalid), params | {"reverse": False}, 450)


def test_native_window_follows_direction_and_stops_at_cut(tmp_path):
    from tools.local_mask import window
    from tools.make_fixture import make

    make(tmp_path)
    movie = tmp_path / "lantern.mp4"
    before, tb, reason = window(movie, 3600, 1600, False)
    assert reason == "cut" and before[0][0] == 3600 and before[-1][1] == 4000
    after, _, reason = window(movie, 4400, 1000, True)
    assert reason == "cut" and after[0][0] == 4400 and after[-1][0] == 4000
    assert len(window(movie, 5000, 5000, False)[0]) == 120
    assert tb[0] / tb[1] > 0
    for reverse in (True, False):
        frames, _, _ = window(movie, 5501, 500, reverse)
        assert frames[0][0] <= 5501 < frames[0][1]
        assert max(f[1] for f in frames) - min(f[0] for f in frames) <= 500


def test_high_rate_window_and_display_rotation(tmp_path):
    import subprocess

    from tools.local_mask import window

    def ffmpeg(*args):
        return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *args])

    path = tmp_path / "fast.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=cyan:s=96x64:r=240:d=1,drawbox=x=10:y=16:w=28:h=20:t=fill:color=red",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        path,
    )
    for anchor, reverse in [(0, False), (998, True)]:
        frames, _, reason = window(path, anchor, 1000, reverse)
        assert reason == "limit"
        assert len(frames) == len({f[2] for f in frames}) == 120
        assert frames[0][0] <= anchor < frames[0][1]
    for angle in (90, -90, 180):
        portrait = tmp_path / f"rotated-{angle}.mp4"
        ffmpeg("-display_rotation", str(angle), "-i", path, "-c", "copy", portrait)
        reference = ffmpeg(
            "-i", portrait, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
        )
        frames, _, _ = window(portrait, 0, 100, False)
        frame = frames[0][3]
        assert frame.size == ((96, 64) if angle == 180 else (64, 96))
        assert np.allclose(
            np.asarray(frame).ravel(), np.frombuffer(reference, dtype=np.uint8), atol=2
        )


def test_face_anchor_uses_recorded_timebase_and_prompt_provenance():
    from types import SimpleNamespace
    from uuid import uuid4

    from indexer.api.routes.masks import Prompt, measured_ms

    sample = SimpleNamespace(pts=9009, box={"tb": [1, 90000]})
    detection = uuid4()
    prompt = Prompt(
        at_ms=measured_ms(sample),
        duration_ms=250,
        box=(0.1, 0.2, 0.6, 0.8),
        label="Atlas",
        decision="reviewed_local_nonpersonal",
        detection_id=detection,
    )
    assert prompt.at_ms == 100
    assert prompt.model_dump(mode="json")["detection_id"] == str(detection)


def test_jump_shrink_and_prompt_rejection():
    from tools.local_mask import plausible

    prompt = (0.05, 0.05, 0.26, 0.26)
    frame = np.zeros((100, 100), dtype=bool)
    frame[6:25, 6:25] = True
    distant = np.roll(frame, 55, axis=1)
    assert plausible(frame, None, prompt)
    assert not plausible(distant, None, prompt)
    assert plausible(np.roll(frame, 8, axis=1), frame, prompt)
    assert not plausible(distant, frame, prompt)
    assert not plausible(np.ones_like(frame), frame, prompt)
    assert not plausible(frame, np.ones_like(frame), prompt)


def test_continuous_session_across_input_batches():
    from types import SimpleNamespace

    from tools.local_mask import propagate

    class Processor:
        prompts = 0
        sessions = 0

        def init_video_session(self, **kwargs):
            self.sessions += 1
            return SimpleNamespace(processed_frames={0: kwargs["video"][0]})

        def add_inputs_to_inference_session(self, **kwargs):
            self.prompts += 1

        def video_processor(self, videos, **kwargs):
            assert len(videos) <= 8
            return SimpleNamespace(pixel_values_videos=[videos])

    def model(session, frame_idx, frame=None):
        if frame_idx:
            assert frame == frame_idx
            assert list(session.processed_frames) == [frame_idx - 1]
            session.processed_frames[frame_idx] = frame
        return frame_idx

    processor = Processor()
    frames = [(0, 0, 0, i) for i in range(120)]
    assert list(propagate(processor, model, frames, {}, "cpu", None)) == list(range(120))
    assert processor.prompts == processor.sessions == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_follow_across_windows_has_no_duplicate_or_missing_pts(monkeypatch, reverse):
    from indexer.worker.stages.mask import continuous
    from tools import local_mask

    starts = []
    times = list(range(0, 1701, 100))
    if reverse:
        times.reverse()

    def window(path, at, length, back):
        starts.append(at)
        i = times.index(at)
        assert back == reverse
        return [[t] for t in times[i : i + 6]], [1, 1000], "limit" if i + 6 < len(times) else "cut"

    def predict(runtime, frames, request, seed):
        assert (seed is None) == (len(starts) == 1)
        for (ms,) in frames[int(seed is not None) :]:
            yield {"at": ms, "end": ms + 100, "pts": str(ms)}, True

    monkeypatch.setattr(local_mask, "window", window)
    monkeypatch.setattr(local_mask, "predict", predict)
    chunks = list(
        local_mask.chunks(
            "fixture",
            {"follow": True, "at_ms": times[0], "duration_ms": 5000, "reverse": reverse},
            (None, None, "cpu"),
        )
    )
    assert chunks.pop() == {"done": "cut"}
    direction = -1 if reverse else 1
    rows = [row for chunk in chunks for row in chunk["frames"][::direction]]
    assert [row["at"] for row in rows] == times
    assert all(continuous(a, b, reverse) for a, b in itertools.pairwise(rows))
    assert not continuous(rows[0], rows[-1], reverse)
    assert not continuous(rows[0], rows[0], reverse)


def test_reanchor_requires_a_unique_measured_match():
    from PIL import Image

    from tools.local_mask import relocated

    image = np.zeros((100, 160, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[40:66, 50:74] = True
    image[mask] = [205, 80, 25]
    image[43:50, 55:67] = [35, 170, 230]
    first = Image.fromarray(image)
    shifted = np.roll(image, 9, axis=1)
    recovered = relocated(first, Image.fromarray(shifted), mask)
    np.testing.assert_array_equal(recovered, np.roll(mask, 9, axis=1))
    assert relocated(first, Image.fromarray(np.zeros_like(image)), mask) is None
    assert relocated(first, Image.fromarray(np.full_like(image, 128)), mask) is None
    assert relocated(first, first, np.zeros_like(mask)) is None
    # Two plausible targets equally far from the old center must never be joined.
    small = np.zeros_like(image)
    small[32:72, 55:65] = [240, 60, 20]
    pair = np.roll(small, -15, axis=1) + np.roll(small, 15, axis=1)
    assert relocated(Image.fromarray(small), Image.fromarray(pair), small[:, :, 0] > 0) is None
