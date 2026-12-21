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


def verify(folder, wespeaker=False):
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
        [
            sys.executable,
            "-m",
            "tools.track_compare",
            "voice",
            str(path),
            "automatic",
            *(["--wespeaker", "--corroborate"] if wespeaker else []),
        ],
        input=json.dumps(rows).encode(),
    )
    if json.loads(result) != [[0, 1, 2, 3, 4]]:
        raise ValueError("The five synthetic groups did not merge cleanly")
    print("All five synthetic groups matched. The other voice stayed separate.")
    from tools.track_compare import (
        clusters,
        corroborate_speakers,
        reconcile_speakers,
        representatives,
    )

    # Treat all 12 turns as independently fragmented tracks. Vary which
    # speaker and noise condition is encountered first, without re-encoding.
    clips = [{"start_ms": a, "end_ms": b} for item in rows for a, b in item["spans"]]
    vectors, threshold = representatives("voice", path, clips, wespeaker=wespeaker)
    if wespeaker:
        fallback, cutoff = representatives("voice", path, clips)
    rng = np.random.default_rng(294)
    for _ in range(100):
        order = rng.permutation(len(clips))
        shuffled = [clips[i] for i in order]
        current = [vectors[i] for i in order]
        grouped = clusters(shuffled, current, threshold)
        if wespeaker:
            other = [fallback[i] for i in order]
            grouped = corroborate_speakers(
                shuffled, grouped, current, clusters(shuffled, other, cutoff)
            )
            grouped = reconcile_speakers(shuffled, grouped, current, other)
        members = {frozenset(int(order[i]) for i in group) for group in grouped}
        if members != {frozenset(range(10)), frozenset((10, 11))}:
            raise ValueError("Fragmented turns split or crossed speakers")
    print("Two speakers stayed distinct in 100 permutations of 12 separate phrases.")


def paired_phrases(folder, wespeaker=False):
    """Check speaker separation when both voices say exactly the same words."""
    from itertools import combinations

    from tools import track_compare as tc

    folder = Path(folder)
    subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            r"""$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$texts=@(
"The music starts after the sun sets.",
"We decided to stay home and make dinner.",
"Can you find the jacket that I wore at the bowling alley?",
"My neighbor keeps a yellow bicycle in the garage.",
"The desk is standing right next to the window.",
"Tell me where to go so I can meet you there.",
"Have you already packed all the bags?",
"They collected more than thirty stones from the beach."
)
$rates=@(-2,1,0,2,-1,1,-2,0)
for($i=0;$i -lt 8;$i++){
    for($j=0;$j -lt 2;$j++){
        $voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voice.SelectVoice(@("Microsoft Hazel Desktop","Microsoft Zira Desktop")[$j])
        $voice.Rate=$rates[$i]
        $voice.SetOutputToWaveFile("$PWD/pair-$i-$j.wav")
        $voice.Speak($texts[$i])
        $voice.Dispose()
    }
}
""",
        ],
        cwd=folder,
        check=True,
    )
    rows = []
    path = folder / "paired.wav"
    with wave.open(str(path), "wb") as f:
        for i in range(8):
            for j in range(2):
                with wave.open(str(folder / f"pair-{i}-{j}.wav"), "rb") as src:
                    if not i and not j:
                        f.setparams(src.getparams())
                    rate = src.getframerate()
                    start = round(1000 * f.getnframes() / rate)
                    x = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(float)
                    if i in (1, 3, 5):
                        x += np.random.default_rng(i * 2 + j).normal(0, 0.22 * x.std(), len(x))
                    f.writeframes(np.clip(x, -32768, 32767).astype("<i2").tobytes())
                    rows.append({"start_ms": start, "end_ms": round(1000 * f.getnframes() / rate)})
                    f.writeframes(bytes(2 * rate))
    vecs, thr = tc.representatives("voice", path, rows, wespeaker=wespeaker)
    result = tc.clusters(rows, vecs, thr)
    if wespeaker:
        fallback, cutoff = tc.representatives("voice", path, rows)
        result = tc.corroborate_speakers(rows, result, vecs, tc.clusters(rows, fallback, cutoff))
        result = tc.reconcile_speakers(rows, result, vecs, fallback)
    pairs = [(a, b) for group in result for a, b in combinations(group, 2)]
    correct = sum(a % 2 == b % 2 for a, b in pairs)
    print(
        "Identical phrases across voices",
        correct,
        "of 56 same-speaker pairs,",
        len(pairs) - correct,
        "wrong pairs",
    )
    if correct != 56 or correct != len(pairs):
        raise ValueError("Unexpected speaker grouping across paired phrases")

    if wespeaker:
        verify_diarization(path, rows)


def verify_diarization(path, phrases):
    """Score fresh ONNX diarization and grouping, independently of known turn boundaries."""
    from tools.local_tracks import voices

    with wave.open(str(path)) as audio:
        duration = int(1000 * audio.getnframes() / audio.getframerate())
    for method in ("wespeaker", "hybrid"):
        turns = voices(str(path), 0, duration, wespeaker=method == "wespeaker")
        clean = {}
        for key, start, end, overlap in turns:
            if not overlap and not key.startswith("uncertain-"):
                clean.setdefault(key, []).append((start, end))
        rows = [
            {"spans": spans, "start_ms": spans[0][0], "end_ms": spans[0][1]}
            for spans in clean.values()
        ]
        result = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "tools.track_compare",
                "voice",
                str(path),
                "automatic",
                "--wespeaker",
                "--corroborate",
            ],
            input=json.dumps(rows).encode(),
        )
        membership = {i: min(group) for group in json.loads(result) for i in group}
        # Match at the known center of each phrase only. Do not reward missing turns.
        observed = []
        for phrase in phrases:
            middle = (phrase["start_ms"] + phrase["end_ms"]) // 2
            hits = [
                membership.get(i, i)
                for i, row in enumerate(rows)
                if any(a <= middle < b for a, b in row["spans"])
            ]
            if len(hits) != 1:
                raise ValueError("Missing or overlapping synthetic speaker")
            observed.append(hits[0])
        if len(set(observed)) != 2 or any(
            group != observed[i % 2] for i, group in enumerate(observed)
        ):
            raise ValueError("Split or mixed synthetic voices")
        print(method, len(rows), "initial tracks, 2 groups, all 16 phrase centers correct")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--wespeaker", action="store_true", help="Test WeSpeaker with ERes2Net corroboration"
        )
        options = parser.parse_args()
        verify(folder, options.wespeaker)
        paired_phrases(folder, options.wespeaker)
