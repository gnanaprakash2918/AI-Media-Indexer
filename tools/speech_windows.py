"""Bounded ASR on normalized review audio. All offsets refer to 16 kHz samples."""

import subprocess
from collections import Counter
from dataclasses import dataclass

import numpy as np

RATE = 16000


@dataclass(frozen=True)
class Window:
    origin: int
    start: int
    end: int
    audio: np.ndarray


def pcm_windows(stream, core=600 * RATE, guard=5 * RATE):
    if not 0 <= guard < core:
        raise ValueError("Invalid speech window")
    origin = start = 0
    data = bytearray()
    while True:
        need = 2 * (start - origin + core + guard)
        while len(data) < need:
            chunk = stream.read(min(1 << 20, need - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) % 2:
            raise ValueError("Truncated audio sample")
        through = origin + len(data) // 2
        if start >= through:
            return
        end = min(through, start + core)
        signal = np.frombuffer(data, dtype="<i2").astype(np.float32)
        signal /= 32768
        yield Window(origin, start, end, signal)
        del signal
        if end == through and len(data) < need:
            return
        start = end
        keep = max(start - guard, origin)
        del data[: (keep - origin) * 2]
        origin = keep


def owned(segment, window):
    """Keep context for recognition but publish only words owned by this core."""
    words = segment.words or []
    parts = []
    for token in words or [segment]:
        a = window.origin + round(token.start * RATE)
        b = window.origin + round(token.end * RATE)
        if a < b and 2 * window.start <= a + b < 2 * window.end:
            parts.append((a, b, token.word if words else token.text))
    if not parts:
        return None
    start = round(parts[0][0] * 1000 / RATE)
    end = round(parts[-1][1] * 1000 / RATE)
    text = (segment.text if len(parts) == len(words) else "".join(p[2] for p in parts)).strip()
    if text and 0 <= start < end:
        return start, end, text
    return None


def transcribe(model, windows, language, detect, report):
    cues = []
    languages = []
    votes: Counter[str] = Counter()
    for window in windows:
        core = window.audio[window.start - window.origin : window.end - window.origin]
        if np.any(core):
            selected = detect(model, core) if language == "und" else language
            segments, info = model.transcribe(
                window.audio,
                language=selected,
                vad_filter=False,
                word_timestamps=True,
                beam_size=5,
                temperature=0,
                hallucination_silence_threshold=2.0,
                condition_on_previous_text=False,
            )
            for segment in segments:
                if segment.avg_logprob <= -1.2 or segment.compression_ratio >= 2.6:
                    continue
                row = owned(segment, window)
                if row and (not cues or row != cues[-1]):
                    cues.append(row)
                    languages.append(info.language)
                    votes[info.language] += row[1] - row[0]
                    report(min(row[1], window.end * 1000 // RATE), len(cues))
        report(window.end * 1000 // RATE, len(cues))
    return {
        "language": votes.most_common(1)[0][0] if votes else language,
        "cues": cues,
        "cue_languages": languages,
    }


def long_recording(model, path, language, detect, report):
    # One sequential decode. Context is kept in the rolling buffer, without
    # re-seeking the input or writing temporary raw audio files.
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-af",
        "aresample=16000:async=1:first_pts=0",
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        try:
            result = transcribe(model, pcm_windows(process.stdout), language, detect, report)
            if process.wait():
                raise ValueError("Audio decode failed")
            return result
        finally:
            if process.poll() is None:
                process.kill()
