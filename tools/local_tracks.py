"""One isolated, local model process per bounded, reviewed rendition window."""

import json
import subprocess
import sys

import numpy as np

from tools.index_progress import report
from tools.track_models import BASE, SEG, SOUND, WESPEAKER, ready


def audio_window(path, start, end):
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
    return np.frombuffer(audio, dtype="<f4")


def sound_windows(samples):
    """Plan in original 16 kHz ticks. Separate runs across 750 ms of near-silence."""
    if not len(samples):
        return
    block = 160
    peaks = np.maximum.reduceat(np.abs(samples), np.arange(0, len(samples), block))
    active = np.flatnonzero(peaks >= 1e-5)
    if not len(active):
        return
    for run in np.split(active, np.flatnonzero(np.diff(active) > 75) + 1):
        a = int(run[0]) * block
        b = min(len(samples), (int(run[-1]) + 1) * block)
        # Tail-align a full window whenever possible. Model padding never extends source time.
        last = max(a, b - 48000)
        for i in range(a, last, 24000):
            yield i, i + 48000
        yield last, b


def sounds(path, start, end):
    import sherpa_onnx as s

    samples = audio_window(path, start, end)
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite samples")
    config = s.AudioTaggingConfig(
        model=s.AudioTaggingModelConfig(
            zipformer=s.OfflineZipformerAudioTaggingModelConfig(
                model=str(BASE / SOUND / "model.onnx")
            ),
            num_threads=2,
        ),
        labels=str(BASE / SOUND / "class_labels_indices.csv"),
        top_k=5,
    )
    engine = s.AudioTagging(config)
    output = []
    for i, stop in sound_windows(samples):
        chunk = samples[i:stop]
        a = start + i // 16
        b = min(end, a + len(chunk) // 16)
        if b <= a or np.max(np.abs(chunk)) < 1e-5:
            continue
        stream = engine.create_stream()
        stream.accept_waveform(16000, np.pad(chunk, (0, 48000 - len(chunk))))
        for event in engine.compute(stream):
            if event.prob >= 0.35:
                output.append([a, b, event.name, event.prob])
        report(b, len(output))
    return output


def voices(path, start, end, *, wespeaker=False):
    import sherpa_onnx as s

    samples = audio_window(path, start, end)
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
            model=str(BASE / (WESPEAKER if wespeaker else "speaker.onnx")), num_threads=2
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

    if wespeaker:
        # Sherpa can return a single local label across alternating voices.
        # Check each clean turn against the same-label speaker centroids.
        bounded = [(a, min(b, a + 30000), speaker) for a, b, speaker in spans if b - a >= 800]
        return cluster(bounded, encode, minimum=800)
    return cluster(spans, encode)


def cluster(spans, encode, *, minimum=1000):
    """Split merged speech islands using clean turns. Discard vectors before returning."""
    centres: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    speakers: list[str] = []
    output = []
    for index, (a, b, local) in enumerate(spans, 1):
        report(b, index)
        overlap = any(x < b and y > a and label != local for x, y, label in spans)
        vector = encode(a, b) if not overlap and b - a >= minimum else None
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
                    # A noisy last turn must not outweigh all earlier clean speech.
                    sums[i] = sums[i] + vector
                    centres[i] = sums[i] / np.linalg.norm(sums[i])
            else:
                key = str(len(centres))
                centres.append(vector)
                sums.append(vector)
                speakers.append(local)
        output.append([key, a, b, overlap])
    return output


def detector_image(frame, long_edge=640):
    if frame.rotation % 90:
        raise ValueError("Unsupported display rotation")
    scale = min(1, long_edge / max(frame.width, frame.height))
    w, h = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
    image = frame.reformat(width=w, height=h, format="bgr24").to_ndarray()
    return np.ascontiguousarray(np.rot90(image, frame.rotation // 90))


def track_candidates(detector, image):
    # main's YuNet produces proposals from 0.60. Only commit high-confidence
    # observations to the tracker. A weak proposal must not suppress a retry
    # or mask a second landmark check for an already-indexed box.
    _, found = detector.detect(image)
    if found is None:
        return None
    selected = found[found[:, -1] >= 0.8]
    return selected if len(selected) else None


def detect_faces(detector, image, recover=True):
    """Retry missed rolls at the same measured frame and restore source landmarks."""
    import cv2

    h, w = image.shape[:2]
    detector.setInputSize((w, h))
    found = track_candidates(detector, image)
    if found is not None or not recover:
        return found
    # Skip blank frames and never add a second, speculative detection to
    # a frame with an existing face.
    if np.ptp(image[::8, ::8], axis=(0, 1)).max() < 16:
        return None
    for angle in (-25, 25):
        rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        upright = cv2.warpAffine(image, rotation, (w, h), borderMode=cv2.BORDER_REPLICATE)
        candidates = track_candidates(detector, upright)
        if candidates is None:
            continue
        if len(candidates) != 1:
            return None
        face = candidates[0].copy()
        x, y, a, b = face[:4]
        if face[-1] < 0.85 or min(a, b) < 24:
            continue
        inverse = cv2.invertAffineTransform(rotation)
        eyes = face[4:14].reshape(5, 2)
        points = np.vstack((eyes, [[x, y], [x + a, y], [x + a, y + b], [x, y + b]]))
        source = points @ inverse[:, :2].T + inverse[:, 2]
        if np.any(source[:5] < 0) or np.any(source[:5] >= [w, h]):
            continue
        lower = source[5:].min(axis=0)
        face[:4] = [*lower, *(source[5:].max(axis=0) - lower)]
        face[4:14] = source[:5].flatten()
        return face[None, :]
    return None


def frame_faces(frame, image, detector, recover=True):
    """Keep the existing detector coordinates, retry an empty HD frame at higher resolution."""
    found = detect_faces(detector, image, recover)
    if found is not None or not recover or max(frame.width, frame.height) <= 640:
        return image, found
    if np.ptp(image[::8, ::8], axis=(0, 1)).max() < 16:
        return image, None
    detailed = detector_image(frame, long_edge=1600)
    found = detect_faces(detector, detailed, recover=False)
    return detailed, found


def faces(path, start, end, objects=False):
    import av
    import cv2

    cv2.setNumThreads(2)
    if objects:
        from tools.local_objects import Detector

        detector = Detector()
    else:
        from tools.main_faces import detector as create_detector

        detector = create_detector()
    output = []
    with av.open(path, options={"protocol_whitelist": "file"}) as source:
        video = source.streams.video[0]
        tb = video.time_base
        source.seek(int(start / (1000 * tb)), stream=video, backward=True)
        next_at = start
        previous = None
        retry_at = start
        for frame in source.decode(video):
            if frame.pts is None:
                raise ValueError("Missing timestamp")
            ms = round(frame.pts * tb * 1000)
            if ms >= end:
                break
            if ms < next_at:
                continue
            next_at += 200
            if next_at <= ms:
                next_at = ms + 200
            image = detector_image(frame)
            h, w = image.shape[:2]
            small = cv2.resize(image, (32, 18)).astype(np.float32)
            cut = previous is None or bool(np.mean(np.abs(small - previous)) > 42)
            previous = small
            if objects:
                boxes = detector.detect(image)
                found = None
            else:
                # Retry immediately on a lost face, then at most once a
                # second while the shot remains empty.
                measured, found = frame_faces(frame, image, detector, recover=ms >= retry_at)
                h, w = measured.shape[:2]
                if found is not None:
                    retry_at = ms
                elif ms >= retry_at:
                    retry_at = ms + 1000
                boxes = []
            if found is not None:
                for row in found:
                    x, y, width, height = map(float, row[:4])
                    box = [
                        max(0, x / w),
                        max(0, y / h),
                        min(1, (x + width) / w),
                        min(1, (y + height) / h),
                    ]
                    if box[0] < box[2] and box[1] < box[3]:
                        boxes.append([box, float(row[-1])])
            stop = min(end, ms + max(1, round((frame.duration or 1) * tb * 1000)))
            output.append([ms, stop, frame.pts, tb.numerator, tb.denominator, cut, boxes])
            report(ms, len(output))
    return output


if __name__ == "__main__":
    kind, path, first, last = sys.argv[1:5]
    wespeaker = kind == "voice" and sys.argv[5:] == ["--wespeaker"]
    start, end = int(first), int(last)
    if start < 0 or not 0 < end - start <= 300000 or not ready("wespeaker" if wespeaker else kind):
        raise ValueError("Invalid model or window")
    from functools import partial

    detect = {
        "object": partial(faces, objects=True),
        "face": faces,
        "voice": partial(voices, wespeaker=wespeaker),
        "sound": sounds,
    }[kind]
    print(json.dumps(detect(path, start, end), allow_nan=False))
