"""Local pyannote 3.1 and WeSpeaker adapter. Only installation may use the hub."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from tools.voice_intervals import (
    MIN_ANCHOR_SIMILARITY,
    WESPEAKER_MIN_MS,
    WESPEAKER_SAMPLE_MS,
    speech_intervals,
)

ROOT = Path(".local/models/pyannote")
PIPELINE = "pyannote/speaker-diarization-3.1"
ENCODER = "pyannote/wespeaker-voxceleb-resnet34-LM"


def turns(spans, encode, start, end):
    """Use the diarizer's label across clean turns. Never publish a voiceprint."""
    result = []
    anchors = {}
    valid = [row for row in spans if start <= row[0] < row[1] <= end]
    for i, (a, b, speaker, overlap) in enumerate(speech_intervals(valid)):
        if overlap or b - a < WESPEAKER_MIN_MS:
            result.append([f"uncertain-{i}", a, b, overlap])
            continue
        vector = encode(a, min(b, a + WESPEAKER_SAMPLE_MS))
        if vector is None:
            result.append([f"uncertain-{i}", a, b, False])
            continue
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length < 1e-9:
            result.append([f"uncertain-{i}", a, b, False])
            continue
        vector = vector / (length + 1e-9)
        anchor = anchors.setdefault(speaker, vector)
        if anchor.shape != vector.shape or anchor @ vector < MIN_ANCHOR_SIMILARITY:
            result.append([f"uncertain-{i}", a, b, False])
            continue
        result.append([str(speaker), a, b, False])
    return result


def load(install=False):
    if not install:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["PYANNOTE_CACHE"] = str(ROOT.resolve())
    import torch
    from pyannote.audio import Inference, Model, Pipeline

    token = os.environ.get("HF_TOKEN") if install else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = Pipeline.from_pretrained(PIPELINE, use_auth_token=token, cache_dir=str(ROOT))
    encoder = Model.from_pretrained(ENCODER, use_auth_token=token, cache_dir=str(ROOT))
    if pipeline is None or encoder is None:
        raise RuntimeError("Check approved pyannote model access")
    pipeline.to(device)
    return pipeline, Inference(encoder, window="whole", device=device)


def voices(path, start, end):
    import torch
    from pyannote.core import Segment

    from tools.local_tracks import audio_window

    samples = audio_window(path, start, end)
    if not len(samples) or not np.any(samples):
        return []
    pipeline, inference = load()
    audio = {"waveform": torch.from_numpy(samples.copy()).unsqueeze(0), "sample_rate": 16000}
    diarization = pipeline(audio, min_speakers=None, max_speakers=None)
    spans = [
        (max(start, start + round(t.start * 1000)), min(end, start + round(t.end * 1000)), label)
        for t, _, label in diarization.itertracks(yield_label=True)
    ]

    def encode(a, b):
        embedding = inference.crop(audio, Segment((a - start) / 1000, (b - start) / 1000))
        return embedding.detach().float().cpu().numpy() if torch.is_tensor(embedding) else embedding

    return turns(spans, encode, start, end)


if __name__ == "__main__":
    if sys.argv[1:] == ["install"]:
        ROOT.mkdir(parents=True, exist_ok=True)
        load(install=True)
        os.environ.pop("HF_TOKEN", None)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.execv(sys.executable, [sys.executable, "-m", "tools.main_voices", "verify"])
    elif sys.argv[1:] == ["verify"]:
        load()
        (ROOT / "ready").write_text(PIPELINE + "\n" + ENCODER)
        print("pyannote 3.1 and WeSpeaker loaded offline")
    else:
        kind, path, first, last = sys.argv[1:]
        start, end = int(first), int(last)
        if kind != "voice" or start < 0 or not 0 < end - start <= 300000:
            raise ValueError("Invalid window")
        print(json.dumps(voices(path, start, end), allow_nan=False))
