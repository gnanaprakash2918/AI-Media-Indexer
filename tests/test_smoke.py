from __future__ import annotations

from pathlib import Path

from apps.api.main import app, create_app
from eval.fixtures.make_timecode_video import format_timecode, make_timecode_video
from packages.core.domain import NormBox


def test_api_startup_import() -> None:
    created = create_app()
    assert app["name"] == "ai-media-indexer-api"
    assert created["name"] == "ai-media-indexer-api"


def test_norm_box_round_trip() -> None:
    box = NormBox(x1=0.1, y1=0.2, x2=0.8, y2=0.9)
    restored = NormBox.model_validate_json(box.model_dump_json())
    assert restored == box


def test_make_timecode_video_fixture(tmp_path: Path) -> None:
    assert format_timecode(3661005) == "01:01:01.005"
    out = make_timecode_video(tmp_path / "tc.mp4", duration_s=2, fps=1)
    assert out.exists()
    assert out.stat().st_size > 0
