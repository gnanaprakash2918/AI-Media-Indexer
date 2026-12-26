"""Transcribe the normalized local preview, returning timed captions to its worker."""

import json
import sys

from .gpu import setup
from .weights import check


def detect(model, audio):
    """Vote across recordings so an opening in another language cannot lock the decoder."""
    from collections import Counter

    import numpy as np

    size = 25 * 16000
    votes: Counter[str] = Counter()
    starts = list(range(0, len(audio), size))
    for i in np.linspace(0, len(starts) - 1, min(len(starts), 11), dtype=int):
        chunk = audio[starts[i] : starts[i] + size]
        if len(chunk) < 16000 and len(starts) > 1 or not np.any(chunk):
            continue
        _, _, probabilities = model.detect_language(audio=chunk)
        for code, probability in probabilities[:3]:
            votes[code] += float(probability)
    return votes.most_common(1)[0][0] if votes else None


def main():
    handles = setup()
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    model = WhisperModel(
        str(check("speech")), device="cuda", compute_type="float16", local_files_only=True
    )
    if len(sys.argv) > 3 and int(sys.argv[3]) > 600000:
        from tools.index_progress import report
        from tools.speech_windows import long_recording

        try:
            data = long_recording(model, sys.argv[1], sys.argv[2], detect, report)
            print(json.dumps(data, allow_nan=False))
        finally:
            for handle in handles:
                handle.close()
        return
    audio = decode_audio(sys.argv[1])
    language = detect(model, audio) if sys.argv[2] == "und" else sys.argv[2]
    # Keep original times. VAD concatenation can span long gaps or drop vocals.
    segments, info = model.transcribe(
        audio,
        language=language,
        vad_filter=False,
        word_timestamps=True,
        beam_size=5,
        temperature=0,
        hallucination_silence_threshold=2.0,
        condition_on_previous_text=False,
    )
    from tools.index_progress import report

    cues = []
    for s in segments:
        if (
            s.text.strip()
            and s.end > s.start
            and s.avg_logprob > -1.2
            and s.compression_ratio < 2.6
        ):
            cues.append((round(s.start * 1000), round(s.end * 1000), s.text.strip()))
        report(round(s.end * 1000), len(cues))
    print(json.dumps({"language": info.language, "cues": cues}, allow_nan=False))
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    main()
