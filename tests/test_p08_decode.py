import os
from pathlib import Path

import pytest

from indexer.media.decode import frames
from indexer.media.windows import cores, pcm_range


def test_core_bounds(tmp_path):
    assert len(list(cores(360000000))) == 600
    rows = list(cores(432000000))
    assert len(rows) == 720 and rows[-1].read_end == 432000000
    assert rows[1].read_start == 595000
    assert pcm_range(0, 610000, 0) == (0, 19520000)
    start, end = pcm_range(360000000, 360000001, 80)
    with (tmp_path / "shard").open("wb+") as raw:
        if os.name == "nt":
            import ctypes
            import msvcrt

            # NTFS requires FSCTL_SET_SPARSE before seeking to the hour-100 marker.
            returned = ctypes.c_ulong()
            if not ctypes.windll.kernel32.DeviceIoControl(
                ctypes.c_void_p(msvcrt.get_osfhandle(raw.fileno())),
                0x900C4,
                None,
                0,
                None,
                0,
                ctypes.byref(returned),
                None,
            ):
                raise ctypes.WinError()
        raw.seek(start)
        raw.write(bytes(range(32)))
        raw.seek(start)
        assert raw.read(end - start) == bytes(range(32))


def test_preroll():
    path = Path(".local/fixtures/lantern.mp4")
    with pytest.raises(PermissionError):
        list(frames(path, 4000, 4100, allowed=(4000, 5000)))
    assert [time for time, _ in frames(path, 3960, 4040, allowed=(0, 14000))] == [3960, 4000]


@pytest.mark.parametrize("delay_video", [True, False])
def test_preview_keeps_offsets_on_playback_clock(tmp_path, delay_video):
    import subprocess

    from indexer.media.decode import pcm_shards
    from indexer.media.probe import probe
    from indexer.media.scenes import scan
    from indexer.worker.stages.index import preview
    from indexer.worker.stages.vision import samples

    original, target = tmp_path / "offset.mp4", tmp_path / "preview.mp4"
    audio = ["-f", "lavfi", "-i", "sine=f=440:d=16" if delay_video else "sine=f=440:d=10"]
    video = ["-i", ".local/fixtures/lantern.mp4"]
    early, late = (audio, video) if delay_video else (video, audio)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            *early,
            "-itsoffset",
            "2",
            *late,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(original),
        ],
        check=True,
    )
    preview(original, target, probe(original))
    duration = probe(target)["duration_ms"]
    offset = 2000 if delay_video else 0
    expected = offset + 4000
    rows = list(samples(target, duration))
    assert rows[0][0] == offset
    assert [row["start_ms"] for row in scan(target, duration, lambda: None)][:2] == [
        offset,
        expected,
    ]
    assert next(ms for ms, _, cut in rows if cut) == expected
    times = [ms for ms, _ in frames(target, expected, expected + 40, allowed=(0, duration))]
    assert times == [expected]
    if delay_video:
        assert not list(frames(target, 0, offset, allowed=(0, duration)))
        with pytest.raises(PermissionError):
            list(frames(target, 0, 100, allowed=(0, 14000)))
    else:
        # Sample-count-based speech decoders must see the initial silence.
        pcm = b"".join(data for _, data in pcm_shards(target, permitted_ms=duration))
        assert not any(pcm[:32000]) and any(pcm[64000:96000])
