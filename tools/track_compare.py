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


@cache
def face_window():
    # SFace returns a landmark-aligned 112 px crop. Fade distant background
    # without erasing the forehead or either side of the face.
    y, x = np.mgrid[:112, :112]
    r = ((x - 56) / 55) ** 2 + ((y - 59) / 62) ** 2
    return np.clip((1.18 - r) / 0.56, 0, 1).astype(np.float32)


def face_vector(image, face, detector, encoder):
    import cv2

    # Realign strongly tilted faces inside the measured region. Never switch
    # to another face if a second detection or a displaced center is present.
    dx, dy = face[6] - face[4], face[7] - face[5]
    tilt = float(np.degrees(np.arctan2(dy, dx)))
    crop = encoder.alignCrop(image, face)
    if 12 <= abs(tilt) <= 65:
        x, y, w, h = map(float, face[:4])
        center = (x + w / 2, y + h / 2)
        transform = cv2.getRotationMatrix2D(center, tilt, 128 / max(w, h))
        transform[:, 2] += np.array([112, 112]) - center
        patch = cv2.warpAffine(image, transform, (224, 224), borderMode=cv2.BORDER_REPLICATE)
        detector.setInputSize((224, 224))
        _, found = detector.detect(patch)
        if found is not None and len(found) == 1:
            refined = found[0]
            center_error = np.linalg.norm(refined[:2] + refined[2:4] / 2 - 112)
            if center_error < 22 and 85 <= max(refined[2:4]) <= 170:
                crop = encoder.alignCrop(patch, refined)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = face_window()
    interior = gray[mask > 0.9]
    # Keep the original evidence and a luminance-normalized, mirrored view.
    # Averaging both discourages matches that only share the same surroundings.
    gain = np.clip(45 / max(float(interior.std()), 1), 0.65, 2.5)
    balanced = np.clip(128 + (gray - interior.mean()) * gain * mask, 0, 255).astype(np.uint8)
    mirror = cv2.cvtColor(cv2.flip(balanced, 1), cv2.COLOR_GRAY2BGR)
    original = normalized(encoder.feature(crop))
    alternate = normalized(encoder.feature(mirror))
    if original is None or alternate is None:
        return None
    return normalized(original + alternate)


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
                    vectors[i] = face_vector(image, matches[0], detector, encoder)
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
    """Pool up to three separate measurements of the same group in memory."""
    samples, counts = [], []
    for row in rows:
        if kind == "face":
            examples = row.get("examples", [row])[:3]
            samples.extend(examples)
            counts.append(len(examples))
            continue
        if "anchor" in row:
            a, b = row["anchor"]
            samples.append({"start_ms": a, "end_ms": b})
            counts.append(1)
            continue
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
        group = vectors[start : start + count]
        if kind == "face":
            # Missing landmarks are not conflicting observations.
            group = [vec for vec in group if vec is not None]
        output.append(consensus(group, 0.40 if kind == "face" else 0.45))
        start += count
    return output, threshold


def simultaneous(left, right):
    first = iter(left)
    span = next(first, None)
    for start, end in right:
        while span and span[1] <= start:
            span = next(first, None)
        if span and span[0] < end:
            return True
    return False


def matches(rows, vectors, threshold, mode):
    if mode == "automatic":
        return clusters(rows, vectors, threshold)
    # Broaden suggestions only for a human to review. No automatic write uses this floor.
    review = threshold - 0.10
    if mode == "clusters":
        return clusters(rows, vectors, review)
    hits = compare(vectors, review)
    if not hits:
        return hits
    return [i for i in hits if not simultaneous(rows[0].get("spans", []), rows[i].get("spans", []))]


if __name__ == "__main__":
    kind, path = sys.argv[1:3]
    mode = sys.argv[3] if len(sys.argv) > 3 else "anchor"
    rows = json.load(sys.stdin)
    limit = 50000 if mode == "automatic" else 512
    if not 0 < len(rows) <= limit or mode not in ("automatic", "clusters", "anchor"):
        raise ValueError("Invalid window")
    vectors, threshold = representatives(kind, path, rows)
    print(json.dumps(matches(rows, vectors, threshold, mode)))
