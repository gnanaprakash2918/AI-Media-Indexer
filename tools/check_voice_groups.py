"""Synthetic speaker regression for Windows and the installed local people environment.

Run with .local/people/Scripts/python.exe -m tools.check_voice_groups.
Creates five groups of speech and a different voice, each with two turns.
The longer turn in three of the first five groups has deterministic white noise.
"""

import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np


def verify(folder):
    base = Path(folder)
    subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            """
    $ErrorActionPreference='Stop'
    Add-Type -AssemblyName System.Speech
    $texts = @(
        "Where is the station?",
        "Can you point to the last building on the left?",
        "This is a test.",
        "Sixteen books were stacked up next to the table.",
        "No one was ready.",
        "Could I have my tickets now please?",
        "It's the blue one.",
        "The old house has been empty all winter.",
        "Open the window.",
        "There are twenty apples in the box.",
        "I will catch the train tomorrow morning.",
        "This is a second voice on the same recording."
    )
    for ($i=0;$i -lt $texts.Count;$i++) {
      $voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
      $voice.SelectVoice($(if ($i -lt 10) { "Microsoft Zira Desktop" } else { "Microsoft Hazel Desktop" }))
      $voice.SetOutputToWaveFile((Join-Path $PWD "$i.wav"))
      $voice.Speak($texts[$i])
      $voice.Dispose()
    }""",
        ],
        cwd=base,
        check=True,
    )
    path = base / "sample.wav"
    rows = []
    with wave.open(str(path), "wb") as dest:
        for i in range(12):
            with wave.open(str(base / f"{i}.wav"), "rb") as src:
                if not i:
                    dest.setparams(src.getparams())
                rate = src.getframerate()
                start = round(dest.getnframes() * 1000 / rate)
                data = src.readframes(src.getnframes())
                if i in [3, 5, 9]:
                    x = np.frombuffer(data, dtype="<i2").astype(float)
                    data = (
                        np.clip(
                            x + np.random.default_rng(i).normal(0, 0.38 * x.std(), len(x)),
                            -32768,
                            32767,
                        )
                        .astype("<i2")
                        .tobytes()
                    )
                dest.writeframes(data)
                end = round(dest.getnframes() * 1000 / rate)
                dest.writeframes(bytes(2 * rate))
                if i % 2 == 0:
                    rows.append({"spans": []})
                item = rows[-1]
                item["spans"].append((start, end))
                item["start_ms"], item["end_ms"] = max(
                    item["spans"], key=lambda pair: pair[1] - pair[0]
                )
    result = subprocess.check_output(
        [sys.executable, "-m", "tools.track_compare", "voice", str(path), "automatic"],
        input=json.dumps(rows).encode(),
    )
    if json.loads(result) != [[0, 1, 2, 3, 4]]:
        raise ValueError("The five synthetic groups did not merge cleanly")
    print("All five synthetic groups matched. The other voice stayed separate.")
    from tools.track_compare import clusters, representatives

    # Treat all 12 turns as independently fragmented tracks. Vary which
    # speaker and noise condition is encountered first, without re-encoding.
    clips = [{"start_ms": a, "end_ms": b} for item in rows for a, b in item["spans"]]
    vectors, threshold = representatives("voice", path, clips)
    rng = np.random.default_rng(294)
    for _ in range(100):
        order = rng.permutation(len(clips))
        grouped = clusters(clips, [vectors[i] for i in order], threshold)
        members = {frozenset(int(order[i]) for i in group) for group in grouped}
        if members != {frozenset(range(10)), frozenset((10, 11))}:
            raise ValueError("Fragmented turns split or crossed speakers")
    print("Two speakers stayed distinct in 100 permutations of 12 separate phrases.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        verify(folder)
