import csv
import io
import json

from indexer.api.routes.exports import render, safe_field


def test_long_multilingual_transcript():
    cue = {
        "start_ms": 432000004,
        "end_ms": 432000805,
        "text": "東京 <b>\n& தமிழ்",
        "language": "und",
        "id": "a",
        "version": 4,
    }
    assert render([cue], "srt").startswith("1\n120:00:00,004 --> 120:00:00,805\n")
    assert (
        render([cue], "vtt")
        == "WEBVTT\n\n1\n120:00:00.004 --> 120:00:00.805\n東京 &lt;b&gt; &amp; தமிழ்\n\n"
    )
    assert json.loads(render([cue], "json"))["cues"] == [cue]
    assert render([cue], "txt").endswith("東京 <b> & தமிழ்\n")


def test_spreadsheet_fields():
    for unsafe in (" @SUM(1)", "=1", "+1", "-1", "\t1", "\n1"):
        assert safe_field(unsafe) == "'" + unsafe
    cue = {
        "start_ms": 1,
        "end_ms": 2,
        "language": "=1",
        "text": ' =1,"quoted"\nx',
        "id": "b",
        "version": 1,
    }
    header, row = csv.reader(io.StringIO(render([cue], "csv")))
    assert len(header) == len(row) == 6
    assert row[2:4] == ["'=1", "'" + cue["text"]]
