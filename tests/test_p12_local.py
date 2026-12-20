import pytest

from indexer.providers.local import validate_result


def test_untrusted_tower_output():
    raw = {"nearest": 1, "score": 0.28}
    assert validate_result(raw, [0, 4000]) == {"start_ms": 4000, "score": 0.28}
    for row in (
        {"nearest": -1, "score": 0.28},
        {"nearest": 2, "score": 0.28},
        {"nearest": 1, "score": float("nan")},
        {"nearest": True, "score": 0.7},
    ):
        with pytest.raises(ValueError):
            validate_result(row, [0, 4000])


def test_fast_cut_between_samples_and_strobe_budget(tmp_path):
    import subprocess

    from indexer.worker.stages.vision import batches

    def samples(name, expression):
        path = tmp_path / f"{name}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=red:s=160x90:r=25:d=2,drawbox=color=blue:t=fill:enable='{expression}'",
                "-threads",
                "1",
                "-c:v",
                "libx264",
                path,
            ],
            check=True,
        )
        return [ms for times, _ in batches(path, 2000) for ms in times]

    assert samples("steady", "0") == [0, 1000]
    assert samples("flash", "eq(n,3)") == [0, 120, 160, 1000]
    assert samples("strobe", "mod(n,2)") == [0, 40, 80, 120, 160, 1000, 1040, 1080, 1120, 1160]


def test_sound_events_fenced_and_merge_only_overlapping_same_labels():
    import pytest

    from indexer.worker.stages.tracks import unpack

    raw = [
        [100, 3100, "Music", 0.7],
        [100, 3100, "Dog", 0.51],
        [1600, 4600, "Music", 0.9],
        [5000, 5400, "Music", 0.72],
    ]
    rows = unpack("sound", raw, 100, 5500)
    assert [(r["label"], r["start_ms"], r["end_ms"]) for r in rows] == [
        ("Music", 100, 4600),
        ("Dog", 100, 3100),
        ("Music", 5000, 5400),
    ]
    assert rows[0]["confidence"] == 0.7
    for bad in [
        [0, 120, "Dog", 0.6],
        [100, 6000, "Dog", 0.6],
        [100, 450, "", 0.8],
        [100, 550, "Dog", float("nan")],
        [100, 550, "Dog", 0.01],
    ]:
        with pytest.raises(ValueError):
            unpack("sound", [bad], 100, 5500)


def test_sound_windows_preserve_absolute_offsets_and_cover_short_tails():
    import numpy as np

    from tools.local_tracks import sound_windows

    silence = np.zeros(16000)
    signal = np.ones(16000)
    assert list(sound_windows(silence)) == []
    assert list(sound_windows(np.concatenate([silence, signal, silence]))) == [(16000, 32000)]
    # Two separate signals, one with an odd final window. Neither may bridge silence.
    audio = np.concatenate([silence, np.ones(80000), silence, signal, silence])
    assert list(sound_windows(audio)) == [
        (16000, 64000),
        (40000, 88000),
        (48000, 96000),
        (112000, 128000),
    ]
    assert list(sound_windows(np.ones(48000))) == [(0, 48000)]
    assert list(sound_windows(np.ones(48016))) == [(0, 48000), (16, 48016)]
