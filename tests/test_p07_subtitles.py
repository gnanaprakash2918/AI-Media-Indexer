import pytest

from indexer.media.subtitles import parse


def test_cue():
    cue = list(parse("1\n100:00:04,000 --> 100:00:05,300\nமீரா Blue Lantern\n\n"))
    assert cue == [(360004000, 360005300, "மீரா Blue Lantern")]
    with pytest.raises(ValueError):
        list(parse("1\n01:00:05,000 --> 01:00:04,000\nReversed"))
