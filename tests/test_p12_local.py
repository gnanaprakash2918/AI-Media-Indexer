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
