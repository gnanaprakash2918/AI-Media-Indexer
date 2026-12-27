from fractions import Fraction
from io import BytesIO

import av
import pytest
from fastapi import HTTPException
from PIL import Image
from pydantic import ValidationError

from indexer.api.routes import regions
from tools.make_fixture import make


def test_fill_removes_interior_without_reading_masked_pixels():
    picture = Image.new("RGB", (12, 12), "blue")
    picture.paste("red", (2, 2, 9, 9))
    regions.fill(picture, (2, 2, 9, 9))
    assert picture.getpixel((3, 5)) == (0, 0, 255)
    assert picture.getpixel((11, 11)) == (0, 0, 255)


def test_region_render_only_contains_selected_silent_frames(tmp_path):
    movie, _ = make(tmp_path)
    edit = regions.Region(
        start_ms=4000, end_ms=4200, x=20, y=20, width=80, height=70, operation="redact"
    )
    rendered = regions.render(movie, 14000, edit)
    with av.open(BytesIO(rendered)) as out:
        assert len(out.streams) == 1 and out.streams[0].type == "video"
        images = list(out.decode(video=0))
        assert len(images) == 5 and images[0].pts == 0
        assert images[-1].pts * images[-1].time_base == Fraction(4, 25)
        for image in images:
            rgb = image.to_image()
            assert max(rgb.getpixel((50, 45))) < 12
            assert rgb.getpixel((200, 45))[2] > 210
    with pytest.raises(HTTPException):
        regions.render(movie, 14000, edit.model_copy(update={"width": 600}))
    with pytest.raises(ValidationError):
        regions.Region.model_validate(edit.model_dump() | {"end_ms": 14000})


async def test_region_requires_current_review_and_local_ownership(search_catalog):
    db, user, _, _, videos, _ = search_catalog
    edit = regions.Region(start_ms=0, end_ms=200, x=0, y=0, width=80, height=70, operation="redact")
    with pytest.raises(HTTPException) as denied:
        await regions.material(db, user, videos[0], edit)
    assert denied.value.status_code == 404


def test_blur_softens_only_the_selected_pixels():
    source = Image.new("RGB", (90, 70), "blue")
    source.paste("red", (0, 0, 45, 70))
    old = source.copy()
    box = (12, 10, 78, 60)
    regions.blur(source, box)
    red, _, blue = source.getpixel((45, 35))
    assert red > 70 and blue > 70
    source.paste(old.crop(box), box)
    assert source.tobytes() == old.tobytes()


async def test_changed_epoch_denies_clip_before_render(search_catalog, monkeypatch):
    from unittest.mock import AsyncMock

    db, user, _, _, videos, _ = search_catalog
    edit = regions.Region(start_ms=0, end_ms=200, x=0, y=0, width=60, height=40, operation="blur")
    data = regions.ReviewedRegion(region=edit, decision="reviewed_entire_silent_nonpersonal_clip")
    render = AsyncMock(return_value=(b"test", "fixture"))
    monkeypatch.setattr(regions, "material", render)
    preview = await regions.preview_region(videos[0], edit, user, db)
    with pytest.raises(HTTPException) as denied:
        await regions.download_region(
            videos[0], preview["id"], data, user | {"epoch": user["epoch"] + 1}, db
        )
    assert denied.value.status_code == 404
    render.assert_awaited_once()
