from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from PIL import Image

from indexer.api.routes import sprites
from tools.make_fixture import make


def test_timeline_bounds_include_final_partial_cue_and_long_hours():
    vtt = sprites.map_text(80001)
    assert "00:01:20.000 --> 00:01:20.001\nsprites/sprites_0001.jpg#xywh=0,0,160,90" in vtt
    assert "sprites_0000.jpg#xywh=480,270,160,90" in vtt
    long = sprites.map_text(432_000_000)
    assert long.count("-->") <= 10000 and "120:00:00.000" in long


def test_sheet_decodes_real_samples(tmp_path):
    movie, _ = make(tmp_path)
    data = sprites.render_sheet(movie, 14000, 0)
    with Image.open(BytesIO(data)) as sheet:
        assert sheet.size == (640, 360)
        assert sheet.getpixel((80, 45))[2] < 20
        assert sheet.getpixel((240, 45))[2] > 210
        assert sheet.getpixel((400, 45))[2] > 210


async def test_denied_playback_blocks_both_resources(search_catalog, monkeypatch):
    db, user, _, _, videos, _ = search_catalog
    for endpoint, args in ((sprites.sprite_map, ()), (sprites.sprite_sheet, ("sprites_0000.jpg",))):
        with pytest.raises(HTTPException) as denied:
            await endpoint(videos[0], *args, user=user, db=db)
        assert denied.value.status_code == 404

    async def allowed(*args):
        return SimpleNamespace(mime="video/mp4", duration_ms=14000)

    monkeypatch.setattr(sprites, "playable", allowed)
    for key in ("sprites_0001.jpg", "../media", "sprites_0000.jpg.bak", "sprites_-1.jpg"):
        with pytest.raises(HTTPException) as bad:
            await sprites.sprite_sheet(uuid4(), key, user=user, db=db)
        assert bad.value.status_code == 404
