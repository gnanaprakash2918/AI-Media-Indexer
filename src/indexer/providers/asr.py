from fractions import Fraction

import numpy as np


def activity(samples, block=480):
    for offset in range(0, len(samples), block):
        chunk = samples[offset : offset + block].astype(np.float32)
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms > 0:
            yield offset, offset + len(chunk), "uncertain" if rms < 100 else "speech"


def word_times(origin, start, end):
    return tuple(origin + round(Fraction(str(x)) * 16000) for x in (start, end))


def stitch(words):
    last = None
    for word in words:
        if word != last:
            yield word
        last = word


def transcribe(path, audio, origin, device, language=None):
    if not any(activity(audio)):
        return
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(path),
        device=device,
        local_files_only=True,
        compute_type="float16" if device == "cuda" else "float32",
    )
    regions, info = model.transcribe(
        audio.astype(np.float32) / 32768, word_timestamps=True, language=language
    )
    for region in regions:
        for word in region.words or []:
            start, end = word_times(origin, word.start, word.end)
            yield {
                "start_sample": start,
                "end_sample": end,
                "word": word.word,
                "confidence": word.probability,
                "language": info.language,
                "language_probability": info.language_probability,
            }
