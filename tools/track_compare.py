"""Run one comparison in isolation. Only candidate indices leave this process."""

import json
import sys
from bisect import bisect_left, insort
from functools import cache

import numpy as np

from tools.local_tracks import audio_window, detector_image
from tools.track_models import BASE, ready


def normalized(vec):
    if vec is None or not np.isfinite(vec).all():
        return None
    norm = np.linalg.norm(vec)
    return vec.flatten() / norm if norm > 1e-6 else None


def clusters(rows, vectors, threshold):
    """Greedy complete-link grouping. A bridge between dissimilar tracks never joins them."""
    valid = {i: v for i, vec in enumerate(vectors) if (v := normalized(vec)) is not None}
    if len(valid) < 2:
        return []

    def spans(i):
        row = rows[i]
        return row.get("spans") or [(row["start_ms"], row["end_ms"])]

    order = sorted(valid, key=lambda i: (spans(i)[0][0], i))
    matrix = np.stack([valid[i] for i in order])
    groups: list[list[int]] = []
    intervals: list[list[tuple[int, int]]] = []
    leaders = np.empty(len(order), dtype=np.int32)
    # Bound pairwise similarity storage even on a long recording. A group must
    # match its first observation, then every other member, before admission.
    for base in range(0, len(order), 64):
        stop = min(base + 64, len(order))
        block = matrix[base:stop] @ matrix[:stop].T
        for i in range(base, stop):
            times = spans(order[i])
            scores = block[i - base]
            candidates = []
            for j in np.flatnonzero(scores[leaders[: len(groups)]] >= threshold):
                group = groups[j]
                if len(group) >= 1000:
                    continue
                taken = intervals[j]
                if any(
                    (pos := bisect_left(taken, (b,))) and taken[pos - 1][1] > a for a, b in times
                ):
                    continue
                score = float(scores[group].min())
                if score >= threshold:
                    candidates.append((score, j))
            candidates.sort(reverse=True)
            if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.06):
                selected = candidates[0][1]
            else:
                selected = len(groups)
                leaders[selected] = i
                groups.append([])
                intervals.append([])
            groups[selected].append(i)
            for a, b in times:
                insort(intervals[selected], (a, b))
    return [
        [order[j] for j in group]
        for group in sorted(groups, key=len, reverse=True)
        if len(group) > 1
    ]


def compare(vectors, threshold):

    anchor = normalized(vectors[0])
    if anchor is None:
        return None
    scores = []
    for i, vec in enumerate(vectors[1:], 1):
        other = normalized(vec)
        if other is not None and (score := float(anchor @ other)) >= threshold:
            scores.append((score, i))
    return [i for _, i in sorted(scores, reverse=True)]


@cache
def face_models():
    import cv2

    if not ready("comparison"):
        raise ValueError("Missing weights")
    cv2.setNumThreads(2)
    detector = cv2.FaceDetectorYN.create(str(BASE / "yunet.onnx"), "", (320, 320), 0.8, 0.3, 100)
    encoder = cv2.FaceRecognizerSF.create(str(BASE / "sface.onnx"), "")
    return detector, encoder


def faces(path, rows):
    import av

    detector, encoder = face_models()
    times: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        times.setdefault(row["start_ms"], []).append(i)
    vectors = [None] * len(rows)
    with av.open(path, options={"protocol_whitelist": "file"}) as source:
        video = source.streams.video[0]
        source.seek(int(min(times) / (1000 * video.time_base)), stream=video, backward=True)
        until = max(times)
        for frame in source.decode(video):
            ms = round(frame.pts * video.time_base * 1000)
            if ms > until:
                break
            if ms not in times:
                continue
            image = detector_image(frame)
            h, w = image.shape[:2]
            detector.setInputSize((w, h))
            _, found = detector.detect(image)
            if found is None:
                continue
            for i in times[ms]:
                # Reacquire the same measured box and landmarks. Abstain on ambiguous matches.
                matches = []
                for face in found:
                    x, y, a, b = face[:4]
                    observed = np.clip([x / w, y / h, (x + a) / w, (y + b) / h], 0, 1)
                    if (
                        min(a, b) >= 24
                        and np.max(np.abs(observed - rows[i]["box"]["xyxy"])) < 0.003
                    ):
                        matches.append(face)
                if len(matches) == 1:
                    vectors[i] = encoder.feature(encoder.alignCrop(image, matches[0])).copy()
    return vectors, 0.55


@cache
def voice_model():
    import sherpa_onnx as s

    if not ready("voice"):
        raise ValueError("Missing weights")
    config = s.SpeakerEmbeddingExtractorConfig(model=str(BASE / "speaker.onnx"), num_threads=2)
    return s.SpeakerEmbeddingExtractor(config)


def voices(path, rows):
    encoder = voice_model()
    start = min(r["start_ms"] for r in rows)
    end = max(r["end_ms"] for r in rows)
    samples = audio_window(path, start, end)

    def vector(row):
        a, b = row["start_ms"] - start, row["end_ms"] - start
        if b - a < 1000:
            return None
        stream = encoder.create_stream()
        stream.accept_waveform(16000, samples[a * 16 : min(b, a + 10000) * 16])
        stream.input_finished()
        return np.asarray(encoder.compute(stream)) if encoder.is_ready(stream) else None

    return [vector(row) for row in rows], 0.65


def _extract(kind, path, rows):
    """Seek to sparse appearances. Keep only a bounded audio/video span in memory."""
    extract = {"face": faces, "voice": voices}[kind]
    order = sorted(range(len(rows)), key=lambda i: rows[i]["start_ms"])
    vectors = [None] * len(rows)
    first = 0
    while first < len(order):
        start = rows[order[first]]["start_ms"]
        end = start
        stop = first
        samples = []
        while stop < len(order):
            row = rows[order[stop]]
            a, b = row["start_ms"], row["end_ms"]
            if not 0 <= a < b:
                raise ValueError("Invalid sample")
            # SFace uses one measured frame. The speaker encoder needs at most ten seconds.
            b = min(b, a + (10000 if kind == "voice" else 1))
            if b - start > 300000 or a - end > 5000:
                break
            samples.append({**row, "end_ms": b})
            end = max(end, b)
            stop += 1
        batch, threshold = extract(path, samples)
        for i, vec in zip(order[first:stop], batch, strict=True):
            vectors[i] = vec
        first = stop
    return vectors, threshold


def consensus(vectors, minimum):
    """Average unit vectors only when a clear majority agree within one track."""
    if len(vectors) == 1:
        return vectors[0]
    valid = [v for vec in vectors if (v := normalized(vec)) is not None]
    if len(valid) <= len(vectors) // 2:
        return None
    matrix = np.stack(valid)
    affinity = matrix @ matrix.T
    # With at most three examples, two competing pairs indicate a bridge.
    pairs = np.argwhere(np.triu(affinity >= minimum, 1))
    if not len(pairs) or (len(valid) == 3 and len(pairs) == 2):
        return None
    return normalized(matrix[np.unique(pairs)].mean(axis=0))


def representatives(kind, path, rows):
    """Pool up to three isolated turns without splicing audio or saving vectors."""
    if kind != "voice":
        return _extract(kind, path, rows)
    samples, counts = [], []
    for row in rows:
        spans = row.get("spans") or [(row["start_ms"], row["end_ms"])]
        longest = sorted(
            {(a, b) for a, b in spans if b - a >= 1000},
            key=lambda span: (span[0] - span[1], span[0]),
        )[:3]
        samples.extend({"start_ms": a, "end_ms": b} for a, b in longest)
        counts.append(len(longest))
    if not samples:
        return [None] * len(rows), 0.65
    vectors, threshold = _extract(kind, path, samples)
    output = []
    start = 0
    for count in counts:
        output.append(consensus(vectors[start : start + count], 0.45))
        start += count
    return output, threshold


if __name__ == "__main__":
    kind, path = sys.argv[1:3]
    mode = sys.argv[3] if len(sys.argv) > 3 else "anchor"
    rows = json.load(sys.stdin)
    limit = 50000 if mode == "automatic" else 512
    if not 0 < len(rows) <= limit or mode not in ("automatic", "clusters", "anchor"):
        raise ValueError("Invalid window")
    vectors, threshold = representatives(kind, path, rows)
    result = (
        clusters(rows, vectors, threshold)
        if mode in ("automatic", "clusters")
        else compare(vectors, threshold)
    )
    print(json.dumps(result))
