"""One isolated, local model process per bounded, reviewed rendition window."""

import json
import subprocess
import sys

import numpy as np

from tools.track_models import BASE, SEG, ready


def voices(path, start, end):
    import sherpa_onnx as s

    # Preserve stream offsets and silence. Never concatenate speech islands.
    audio = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            str(start / 1000),
            "-i",
            path,
            "-map",
            "0:a:0",
            "-t",
            str((end - start) / 1000),
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
        timeout=120,
    ).stdout
    samples = np.frombuffer(audio, dtype="<f4")
    if len(samples) < 1600 or not np.any(samples):
        return []
    config = s.OfflineSpeakerDiarizationConfig(
        segmentation=s.OfflineSpeakerSegmentationModelConfig(
            pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(BASE / SEG / "model.onnx"), window_shift_ratio=0.1
            ),
            num_threads=2,
        ),
        embedding=s.SpeakerEmbeddingExtractorConfig(
            model=str(BASE / "speaker.onnx"), num_threads=2
        ),
        clustering=s.FastClusteringConfig(num_clusters=-1, threshold=0.5),
        min_duration_on=0.25,
        min_duration_off=0.35,
    )
    if not config.validate():
        raise ValueError("Invalid speaker configuration")
    engine = s.OfflineSpeakerDiarization(config)
    rows = engine.process(samples).sort_by_start_time()
    extractor = s.SpeakerEmbeddingExtractor(config.embedding)
    spans = []
    for turn in rows:
        a = max(start, start + round(turn.start * 1000))
        b = min(end, start + round(turn.end * 1000))
        if a < b:
            spans.append((a, b, str(turn.speaker)))

    def encode(a, b):
        stream = extractor.create_stream()
        stream.accept_waveform(16000, samples[(a - start) * 16 : (b - start) * 16])
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        return np.asarray(extractor.compute(stream))

    return cluster(spans, encode)


def cluster(spans, encode):
    """Split merged speech islands using clean turns. Discard vectors before returning."""
    centres: list[np.ndarray] = []
    speakers: list[str] = []
    output = []
    for a, b, local in spans:
        overlap = any(x < b and y > a and label != local for x, y, label in spans)
        vector = encode(a, b) if not overlap and b - a >= 1000 else None
        if vector is None or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-6:
            # A short or overlapping segment cannot establish a speaker match.
            key = f"uncertain-{len(output)}"
        else:
            vector = vector / np.linalg.norm(vector)
            scores = sorted(
                ((float(c @ vector), i) for i, c in enumerate(centres) if speakers[i] == local),
                reverse=True,
            )
            if scores and scores[0][0] >= 0.55:
                score, i = scores[0]
                if len(scores) > 1 and score - scores[1][0] < 0.08:
                    key = f"uncertain-{len(output)}"
                else:
                    key = str(i)
                    combined = centres[i] + vector
                    centres[i] = combined / np.linalg.norm(combined)
            else:
                key = str(len(centres))
                centres.append(vector)
                speakers.append(local)
        output.append([key, a, b, overlap])
    return output


if __name__ == "__main__":
    kind, path, first, last = sys.argv[1:]
    start, end = int(first), int(last)
    if start < 0 or not 0 < end - start <= 300000 or not ready(kind):
        raise ValueError("Invalid model or window")
    print(json.dumps(voices(path, start, end), allow_nan=False))
