"""One isolated, local model process per bounded, reviewed rendition window."""

import json
import subprocess
import sys

import numpy as np

from src.indexer.media.video import configure_scan
from tools.index_progress import report
from tools.track_models import BASE, SEG, SOUND, WESPEAKER, ready
from tools.voice_intervals import (
    MIN_ANCHOR_SIMILARITY,
    WESPEAKER_MIN_MS,
    WESPEAKER_SAMPLE_MS,
    speech_intervals,
)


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
        return wespeaker_turns(spans, encode)
    return cluster(spans, encode)


def wespeaker_turns(spans, encode):
    # Sherpa can return one local label across alternating voices. Bound
    # each centroid sample after identifying interruptions on the full turn.
    def sample(a, b):
        return encode(a, min(b, a + WESPEAKER_SAMPLE_MS))

    return cluster(spans, sample, minimum=WESPEAKER_MIN_MS)


def cluster(spans, encode, *, minimum=1000):
    """Split merged speech islands using clean turns. Discard vectors before returning."""
    centres: list[np.ndarray] = []
    anchors: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    speakers: list[str] = []
    output = []
    for index, (a, b, local, overlap) in enumerate(speech_intervals(spans), 1):
        report(b, index)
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
                if (len(scores) > 1 and score - scores[1][0] < 0.08) or (
                    anchors[i] @ vector < MIN_ANCHOR_SIMILARITY
                ):
                    key = f"uncertain-{len(output)}"
                else:
                    key = str(i)
                    # A noisy last turn must not outweigh all earlier clean speech.
                    sums[i] = sums[i] + vector
                    centres[i] = sums[i] / np.linalg.norm(sums[i])
            else:
                key = str(len(centres))
                centres.append(vector)
                anchors.append(vector)
                sums.append(vector)
                speakers.append(local)
        output.append([key, a, b, overlap])
    return output


def detector_image(frame, long_edge=640, *, scaler=None):
    if frame.rotation % 90:
        raise ValueError("Unsupported display rotation")
    scale = min(1, long_edge / max(frame.width, frame.height))
    w, h = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
    if scaler is None:
        resized = frame.reformat(width=w, height=h, format="bgr24")
    else:
        resized = scaler.reformat(frame, width=w, height=h, format="bgr24")
    image = resized.to_ndarray()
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


def detailed_landmarks(face, detected_shape, detailed_shape):
    """Map YuNet's box and five landmarks between the same oriented frame views."""
    h, w = detected_shape[:2]
    H, W = detailed_shape[:2]
    factors = np.array([W / w, H / h], dtype=np.float32)
    mapped = face.copy()
    mapped[:2] *= factors
    mapped[2:4] *= factors
    points = mapped[4:14].reshape(5, 2)
    points[:] = (points + 0.5) * factors - 0.5
    return mapped


def _new_subject(face, known):
    # Large changes in roll expand the enclosing box. IoU alone can leave
    # duplicates. Be conservative when the centers are too close to resolve.
    x, y, w, h = face[:4]
    for row in known:
        a, b, u, v = row[:4]
        width = max(0, min(x + w, a + u) - max(x, a))
        height = max(0, min(y + h, b + v) - max(y, b))
        if width * height >= 0.40 * min(w * h, u * v):
            return False
    return True


def _confirm_subject(image, detector, face):
    """A weak proposal needs an isolated high-confidence, upright second measurement."""
    import cv2

    x, y, w, h = map(float, face[:4])
    if min(w, h) < 16:
        return None
    tilt = float(np.degrees(np.arctan2(face[7] - face[5], face[6] - face[4])))
    if abs(tilt) > 65:
        return None
    center = (x + w / 2, y + h / 2)
    transform = cv2.getRotationMatrix2D(center, tilt, 128 / max(w, h))
    transform[:, 2] += np.array([112, 112]) - center
    patch = cv2.warpAffine(image, transform, (224, 224), borderMode=cv2.BORDER_REPLICATE)
    detector.setInputSize((224, 224))
    high = track_candidates(detector, patch)
    if high is None or len(high) != 1:
        return None
    refined = high[0]
    if (
        refined[-1] < 0.85
        or np.linalg.norm(refined[:2] + refined[2:4] * 0.5 - 112) > 20
        or not 85 <= max(refined[2:4]) <= 170
    ):
        return None
    inverse = cv2.invertAffineTransform(transform)
    landmarks = refined[4:14].reshape(5, 2) @ inverse[:, :2].T + inverse[:, 2]
    if np.any(landmarks < 0) or np.any(landmarks >= [image.shape[1], image.shape[0]]):
        return None
    # Keep the measured frame box but recover landmarks in the source orientation.
    candidate = face.copy()
    candidate[4:14] = landmarks.flatten()
    candidate[-1] = refined[-1]
    return candidate


def frame_faces(frame, image, detector, recover=True, *, probe=True):
    """Use an independent pass to find a small subject beside a larger face."""
    found = detect_faces(detector, image, recover)
    if not recover or (found is not None and not probe) or max(frame.width, frame.height) <= 640:
        return image, found
    if np.ptp(image[::8, ::8], axis=(0, 1)).max() < 16:
        return image, found
    detailed = detector_image(frame, long_edge=1600)
    height, width = detailed.shape[:2]
    detector.setInputSize((width, height))
    _, more = detector.detect(detailed)
    if more is None:
        return image, found
    known = (
        []
        if found is None
        else [detailed_landmarks(face, image.shape, detailed.shape) for face in found]
    )
    initial = len(known)
    # Bound refinements separately from high-confidence proposals.
    budget = 8
    for candidate in more:
        if not _new_subject(candidate, known):
            continue
        if candidate[-1] < 0.80:
            if not budget:
                continue
            budget -= 1
            candidate = _confirm_subject(detailed, detector, candidate)
            if candidate is None:
                continue
        known.append(candidate)
    if len(known) == initial:
        return image, found
    return detailed, np.stack(known)


def detection_ticks(frames, start, end, indexed):
    """Measure indexed changes as well as the periodic samples used for tracking."""
    anchors = set(indexed)
    next_at = start
    last = None
    for ms, frame in frames:
        if ms >= end:
            break
        if ms < start or ms == last:
            continue
        if ms >= next_at:
            next_at += 200
            if next_at <= ms:
                next_at = ms + 200
        elif ms not in anchors:
            continue
        last = ms
        yield ms, frame


def faces(path, start, end, objects=False, *, query_face=False, indexed=()):
    import av
    import cv2
    from av.video.reformatter import VideoReformatter

    cv2.setNumThreads(2)
    if objects:
        from tools.local_objects import Detector

        detector = Detector(end - start)
    elif query_face:
        from tools.main_faces import detector as create_detector
        from tools.query_faces import detect as scrfd

        detector = None
    else:
        from tools.main_faces import detector as create_detector

        detector = create_detector()
    output = []
    with av.open(path, options={"protocol_whitelist": "file"}) as source:
        video = source.streams.video[0]
        configure_scan(video)
        scaler = VideoReformatter()
        tb = video.time_base
        source.seek(int(start / (1000 * tb)), stream=video, backward=True)
        previous = None
        retry_at = start
        detail_at = start
        prior_detail = None

        def decoded():
            for frame in source.decode(video):
                if frame.pts is None:
                    raise ValueError("Missing timestamp")
                yield frame.pts * tb.numerator * 1000 // tb.denominator, frame

        for ms, frame in detection_ticks(decoded(), start, end, indexed):
            image = detector_image(frame, scaler=scaler)
            h, w = image.shape[:2]
            small = cv2.resize(image, (32, 18)).astype(np.float32)
            cut = previous is None or bool(np.mean(np.abs(small - previous)) > 42)
            previous = small
            if objects:
                boxes = detector.detect(image)
                found = None
            elif query_face:
                found = None
                boxes = []
                scale = max(frame.width, frame.height) / max(w, h)
                primary = scrfd(image)
                for candidate in primary:
                    x, y, right, bottom = map(float, candidate[:4])
                    if min(right - x, bottom - y) * scale >= 32:
                        boxes.append([[x / w, y / h, right / w, bottom / h], float(candidate[-1])])
                # A tilted or shadowed face can escape SCRFD. Only retry a
                # completely empty frame, never overlap a primary detection.
                if primary:
                    retry_at = ms
                elif cut or ms >= retry_at:
                    retry_at = ms + 1000
                    if np.ptp(image[::8, ::8], axis=(0, 1)).max() >= 16:
                        if detector is None:
                            detector = create_detector()
                        alternate = detect_faces(detector, image)
                        if (
                            alternate is not None
                            and len(alternate) == 1
                            and min(alternate[0, 2:4]) * scale >= 32
                        ):
                            found = alternate
                            retry_at = ms
            else:
                # Retry immediately on a lost face, then at most once a
                # second while the shot remains empty.
                # Global shot differences can hide a small moving subject.
                # Skip redundant HD scans only for stationary scenes.
                probe = cut or ms >= detail_at
                if max(frame.width, frame.height) > 640:
                    motion = cv2.resize(image, (128, 72), interpolation=cv2.INTER_AREA)
                    if prior_detail is not None and not probe:
                        change = cv2.absdiff(motion, prior_detail)
                        probe = np.count_nonzero(change.max(axis=2) > 24) >= 4
                    prior_detail = motion
                measured, found = frame_faces(
                    frame, image, detector, recover=cut or ms >= retry_at, probe=probe
                )
                if measured is not image:
                    detail_at = ms
                elif probe:
                    detail_at = ms + 600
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
            next_tick = frame.pts + (frame.duration or 1)
            stop = min(end, max(ms + 1, next_tick * tb.numerator * 1000 // tb.denominator))
            output.append([ms, stop, frame.pts, tb.numerator, tb.denominator, cut, boxes])
            report(ms, len(output))
    return output


def detect_window(kind, path, start, end, options, indexed):
    if kind in ("face", "object"):
        return faces(
            path,
            start,
            end,
            objects=kind == "object",
            query_face=kind == "face" and "--query-decompose" in options,
            indexed=indexed,
        )
    if kind == "voice":
        return voices(path, start, end, wespeaker=options == ["--wespeaker"])
    if kind == "sound":
        return sounds(path, start, end)
    raise ValueError("Unknown detector")


if __name__ == "__main__":
    kind, path, first, last, *options = sys.argv[1:]
    wespeaker = kind == "voice" and options == ["--wespeaker"]
    start, end = int(first), int(last)
    if start < 0 or not 0 < end - start <= 300000 or not ready("wespeaker" if wespeaker else kind):
        raise ValueError("Invalid model or window")
    indexed = json.load(sys.stdin) if "--indexed-ticks" in options else ()
    print(json.dumps(detect_window(kind, path, start, end, options, indexed), allow_nan=False))
