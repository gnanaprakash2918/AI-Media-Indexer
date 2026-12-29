"""Bounded ASR on normalized review audio. All offsets refer to 16 kHz samples."""

import itertools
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


def decode(model, signal, language, beam):
    return model.transcribe(
        signal,
        language=language,
        vad_filter=False,
        word_timestamps=True,
        beam_size=beam,
        temperature=0,
        hallucination_silence_threshold=2.0,
        condition_on_previous_text=False,
    )


def retry_region(model, window, row, language, segment):
    """Revisit one weak utterance without publishing its surrounding speech."""
    start, end, _ = row
    left = max(window.start, start * 16)
    right = min(window.end, end * 16)
    if not 0 < right - left <= 30 * RATE:
        return None
    origin = max(window.origin, left - RATE)
    audio = window.audio[origin - window.origin : right + RATE - window.origin]
    region = Window(origin, left, right, audio)
    candidates, info = decode(model, audio, None if language == "und" else language, 8)
    parts = []
    for candidate in candidates:
        value = owned(candidate, region)
        if not value:
            continue
        if not (
            candidate.avg_logprob > max(-0.8, segment.avg_logprob + 0.15)
            and candidate.compression_ratio < 2.6
            and getattr(candidate, "no_speech_prob", 0) < 0.6
            and start <= value[0] < value[1] <= end
        ):
            return None
        parts.append(value)
    # A confident single word cannot replace an entire long utterance.
    if not parts or sum(b - a for a, b, _ in parts) < 0.6 * (end - start):
        return None
    if any(a[1] > b[0] for a, b in itertools.pairwise(parts)):
        return None
    return parts, info.language


def transcribe(model, windows, language, detect, report):
    cues = []
    languages = []
    votes: Counter[str] = Counter()
    for window in windows:
        core = window.audio[window.start - window.origin : window.end - window.origin]
        if np.any(core):
            selected = detect(model, core) if language == "und" else language
            segments, info = decode(model, window.audio, selected, 5)
            retries = 12
            for segment in segments:
                row = owned(segment, window)
                if not row:
                    continue
                retry = None
                if (
                    retries
                    and -2 < segment.avg_logprob <= -0.9
                    and getattr(segment, "no_speech_prob", 0) < 0.6
                ):
                    retries -= 1
                    retry = retry_region(model, window, row, language, segment)
                if retry is None and not (
                    segment.avg_logprob > -1.2 and segment.compression_ratio < 2.6
                ):
                    continue
                rows, locale = retry or ([row], info.language)
                for cue in rows:
                    if cues and cue == cues[-1]:
                        continue
                    cues.append(cue)
                    languages.append(locale)
                    votes[locale] += cue[1] - cue[0]
                    report(min(cue[1], window.end * 1000 // RATE), len(cues))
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
