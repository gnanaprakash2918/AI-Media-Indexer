"""Transcribe the normalized local preview, returning timed captions to its worker."""

import json
import sys

from .gpu import setup
from .weights import check


def main():
    handles = setup()
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(check("speech")), device="cuda", compute_type="float16", local_files_only=True
    )
    language = sys.argv[2]
    segments, info = model.transcribe(
        sys.argv[1],
        language=None if language == "und" else language,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    cues = [
        (round(s.start * 1000), round(s.end * 1000), s.text.strip())
        for s in segments
        if s.text.strip()
    ]
    print(json.dumps({"language": info.language, "cues": cues}, allow_nan=False))
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    main()
