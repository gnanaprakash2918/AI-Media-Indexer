"""Generate a local Windows voice sample and measure the word-aligned CUDA path."""

import json
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from .gpu import setup
from .weights import check

SENTENCE = "The blue lantern is on the table. The train leaves at noon."


def main():
    handles = setup()
    import numpy as np
    from faster_whisper.audio import decode_audio

    from src.indexer.providers.asr import transcribe

    with tempfile.TemporaryDirectory() as tmp:
        program = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SetOutputToWaveFile((Join-Path $PWD 'voice.wav'))
$voice.Speak('{SENTENCE}')
$voice.Dispose()
"""
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", program],
            cwd=tmp,
            check=True,
            timeout=45,
        )
        samples = decode_audio(str(Path(tmp) / "voice.wav"), sampling_rate=16000)
        pcm = np.clip(np.round(samples * 32768), -32768, 32767).astype(np.int16)
        root = check("speech")
        start = perf_counter()
        words = list(transcribe(root, pcm, 0, "cuda"))
        elapsed = perf_counter() - start
        expected = re.findall(r"\w+", SENTENCE.lower())
        actual = re.findall(r"\w+", "".join(row["word"] for row in words).lower())
        if expected != actual or any(
            not 0 <= row["start_sample"] < row["end_sample"] <= len(pcm) + 320 for row in words
        ):
            raise RuntimeError("Synthetic transcript or alignment mismatch")
        print(
            json.dumps(
                {
                    "device": "cuda",
                    "words": len(words),
                    "exact_normalized": True,
                    "audio_seconds": len(pcm) / 16000,
                    "cold_seconds": round(elapsed, 3),
                }
            )
        )
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    main()
