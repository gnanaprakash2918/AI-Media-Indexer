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
