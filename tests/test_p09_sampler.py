import subprocess
from pathlib import Path

import numpy as np
import pytest

from indexer.media.sampler import guards, sample
from indexer.worker.stages.vision import local_change, samples


def test_guard_and_change():
    assert len(guards(360000000)) == 72000
    report = sample(Path(".local/fixtures/lantern.mp4"), 14000)
    assert report.guards == [(0, 0), (5000, 5000), (10000, 10000)]
    assert 4000 in report.extra and len(report.extra) <= 12
    assert report.decoded == 350 and report.inspected == 56
    assert report.complete_for_absence is False


@pytest.mark.parametrize(
    "size,color,first",
    [(24, "white", 2), (24, "red", 12), (36, "0x303030", 4), (48, "0x202020", 16)],
)
def test_index_keeps_brief_local_changes(tmp_path, size, color, first):
    path = tmp_path / "brief.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            (
                f"color=c=black:s=320x180:r=25:d=2,drawbox=x=90:y=70:w={size}:h={size}:"
                f"color={color}:t=fill:enable='between(n,{first},{first + 1})'"
            ),
            "-threads",
            "1",
            "-c:v",
            "libx264",
            path,
        ],
        check=True,
    )
    rows = list(samples(path, 2000))
    ticks = [at for at, _, _ in rows]
    assert ticks == sorted(set(ticks)) and ticks[0] == 0 and ticks[-1] == 1000
    assert any(first * 40 <= at < (first + 2) * 40 for at in ticks)
    assert not any(cut for _, _, cut in rows)
    assert len(ticks) <= 4


def test_scattered_noise_does_not_spend_early_slots():
    delta = np.zeros((36, 64, 3), dtype=np.int16)
    delta[::6, ::6] = 30
    assert not local_change(delta, accumulated=True)
    delta[::6, ::6] = 100
    assert not local_change(delta)
    assert local_change(delta, accumulated=True)


@pytest.mark.parametrize(
    "filters,target",
    [
        # A second, independent flash inside the 180 ms motion interval.
        (
            (
                "drawbox=x=30:y=40:w=36:h=36:t=fill:color=red:enable='eq(n,2)',"
                "drawbox=x=220:y=90:w=36:h=36:t=fill:color=white:enable='eq(n,4)'"
            ),
            160,
        ),
        # A bright detail smaller than the ordinary motion threshold.
        ("drawbox=x=100:y=50:w=10:h=10:t=fill:color=white:enable='eq(n,12)'", 480),
        # Repeated cuts spend the normal budget before a novel late scene.
        (
            (
                "drawbox=color=blue:t=fill:enable='mod(n,2)',"
                "drawbox=color=red:t=fill:enable='eq(n,23)'"
            ),
            920,
        ),
    ],
)
def test_novel_flash_after_motion_or_repeated_cuts(tmp_path, filters, target):
    path = tmp_path / "burst.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=25:d=1," + filters,
            "-threads",
            "1",
            "-c:v",
            "libx264",
            path,
        ],
        check=True,
    )
    ticks = [ms for ms, _, _ in samples(path, 1000)]
    assert ticks == sorted(set(ticks)) and ticks[0] == 0 and len(ticks) <= 5
    if target == 160:
        assert 80 in ticks
    assert target in ticks


def test_distinct_short_appearances_get_burst_slots_without_indexing_every_frame(tmp_path):
    path = tmp_path / "rapid.mp4"
    flashes = list(range(2, 24, 3))
    boxes = ",".join(
        f"drawbox=x={12 + 36 * i}:y=60:w=24:h=24:t=fill:color=white:enable='eq(n,{n})'"
        for i, n in enumerate(flashes)
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=25:d=1," + boxes,
            "-threads",
            "1",
            "-c:v",
            "libx264",
            path,
        ],
        check=True,
    )
    ticks = [ms for ms, _, _ in samples(path, 1000)]
    assert ticks == sorted(set(ticks))
    assert {n * 40 for n in flashes} <= set(ticks)
    assert len(ticks) <= 12


def test_high_rate_cuts_do_not_spend_more_than_the_rolling_budget(tmp_path):
    path = tmp_path / "cuts.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=64x36:r=240:d=3,geq=lum='mod(N*73,220)+16':cb=128:cr=128",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            path,
        ],
        check=True,
    )
    ticks = [ms for ms, _, _ in samples(path, 3000)]
    assert ticks == sorted(set(ticks))
    assert {0, 1000, 2000} <= set(ticks)
    assert 15 < len(ticks) <= 3 * 5 + 14
    assert max(sum(t // 1000 == s for t in ticks) for s in range(3)) <= 12
