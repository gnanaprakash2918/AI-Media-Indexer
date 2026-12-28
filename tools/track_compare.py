"""Run one comparison in isolation. Only candidate indices leave this process."""

import json
import sys
from bisect import bisect_left, insort
from functools import cache
from itertools import combinations

import numpy as np

from src.indexer.media.video import configure_scan
from tools import edgeface, main_faces
from tools.local_tracks import (
    audio_window,
    detailed_landmarks,
    detector_image,
    frame_faces,
    track_candidates,
)
from tools.track_models import BASE, WESPEAKER, enhanced, ready


def normalized(vec):
    if vec is None or not np.isfinite(vec).all():
        return None
    norm = np.linalg.norm(vec)
    return vec.flatten() / norm if norm > 1e-6 else None


def _supported(left, right, matrix, threshold, *, edge=False):
    """A weak pair needs consistent, independent support across the whole set."""
    if max(len(left), len(right)) < 2:
        return False
    a, b = matrix[left], matrix[right]
    cross = a @ b.T
    # Reject dissimilar pairs and tracks supported by just one bridging example.
    floor = 0.17 if edge else max(0.40, threshold - 0.23)
    centroid_floor = 0.40 if edge else threshold - 0.10
    member_floor = 0.48 if edge else threshold
    if cross.min() < floor:
        return False
    for scores, other in ((cross, b), (cross.T, a)):
        if scores.shape[1] == 1:
            continue
        centroid_length = np.linalg.norm(other.sum(axis=0))
        if centroid_length < 1e-6 or (scores.sum(axis=1) / centroid_length).min() < centroid_floor:
            return False
        # Require multiple independently supported rows on BOTH sides.
        # A singleton must itself match at least two members of the larger set.
        supports = np.count_nonzero(scores >= threshold - 0.10, axis=1)
        if np.count_nonzero(supports >= 2) < min(2, len(scores)):
            return False
    # A member must pass the leave-one-out check without using its
    # own embedding to strengthen the group it is being compared with.
    joined = np.concatenate((a, b))
    others = joined.sum(axis=0) - joined
    lengths = np.linalg.norm(others, axis=1)
    return bool(
        (lengths > 1e-6).all()
        and (np.einsum("ij,ij->i", joined, others) >= member_floor * lengths).all()
    )


def _coherent_rivals(i, j, score, scores, means, intervals):
    """A tie can represent the same face in several shots. Require all rivals to agree."""
    if score < 0.64:
        return False
    rivals = np.flatnonzero(scores > score - 0.06)
    if not 0 < len(rivals) <= 8:
        return False
    return all(
        means[a] @ means[b] >= 0.58 and not simultaneous(intervals[a], intervals[b])
        for a, b in combinations([i, j, *rivals], 2)
    )


def _reconcile(groups, intervals, matrix, threshold, *, edge=False):
    """Revisit fragmented groups using independent observations, never just a pair."""
    # Bound both the number of refinement rounds and temporary score storage.
    # Only groups with at least two independent tracks can act as destinations.
    proposal_floor = 0.50 if edge else threshold + 0.02
    for _ in range(10 if edge else 6):
        if len(groups) < 2 or all(len(group) == 1 for group in groups):
            break
        means = np.stack([matrix[group].mean(axis=0) for group in groups])
        means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-6)
        proposals = []
        targets = np.array([i for i, g in enumerate(groups) if 2 <= len(g) < 1000])
        if not len(targets):
            break
        target_means = means[targets]
        for start in range(0, len(groups), 64):
            sample = means[start : start + 64]
            if len(targets) < len(groups) // 2:
                # Avoid an extra full pairwise pass over unrelated singletons.
                plausible = sample @ target_means.T
                candidates = np.flatnonzero(plausible.max(axis=1) >= proposal_floor) + start
            else:
                candidates = np.arange(start, start + len(sample))
            for i, scores in zip(candidates, means[candidates] @ means.T, strict=True):
                scores[i] = -2
                j = int(scores.argmax())
                score = float(scores[j])
                if len(groups[j]) < max(2, len(groups[i])) or score < proposal_floor:
                    continue
                # Even overlapping rivals count as ambiguity, never as proof.
                scores[j] = -2
                if score - scores.max() < 0.06 and not (
                    edge and _coherent_rivals(i, j, score, scores, means, intervals)
                ):
                    continue
                proposals.append((score, i, j))
        taken = set()
        removed = set()
        for _, i, j in sorted(proposals, reverse=True):
            if i in taken or j in taken or len(groups[i]) + len(groups[j]) > 1000:
                continue
            if simultaneous(intervals[i], intervals[j]):
                continue
            if not _supported(groups[i], groups[j], matrix, threshold, edge=edge):
                continue
            groups[j] = sorted(groups[j] + groups[i])
            intervals[j] = sorted(intervals[j] + intervals[i])
            taken.update((i, j))
            removed.add(i)
        if not removed:
            break
        groups = [g for i, g in enumerate(groups) if i not in removed]
        intervals = [v for i, v in enumerate(intervals) if i not in removed]
    return groups


def _seed_order(matrix, threshold):
    """Start from mutually similar triples instead of the first noisy sighting.

    A sample between two dissimilar alternatives is never promoted. Bound the
    local density calculation independently of recording length. Cross-block
    comparisons still use every track.
    """
    for start in range(0, len(matrix), 512):
        sample = matrix[start : start + 512]
        if len(sample) < 3:
            yield from range(start, start + len(sample))
            continue
        scores = sample @ sample.T
        np.fill_diagonal(scores, -2)
        first = scores.argmax(axis=1)
        indices = np.arange(len(sample))
        best = scores[indices, first].copy()
        scores[indices, first] = -2
        second = scores.argmax(axis=1)
        next_best = scores[indices, second]
        agree = np.einsum("ij,ij->i", sample[first], sample[second])
        strength = np.where(
            (next_best >= threshold) & (agree >= threshold), best + next_best + agree, 0
        )
        yield from (start + int(i) for i in np.argsort(-strength, kind="stable"))


def view_score(score, left, right, threshold):
    """A near miss between averages needs two strong, separate view matches."""
    if score >= threshold or score < threshold - 0.08 or left is None or right is None:
        return score
    if min(len(left), len(right)) < 2:
        return score
    evidence = left @ right.T
    strong = evidence >= threshold + 0.06
    # Two different rows and columns must agree. A single exceptional
    # photograph cannot carry an otherwise weak association.
    if np.count_nonzero(strong.any(axis=0)) >= 2 and np.count_nonzero(strong.any(axis=1)) >= 2:
        return threshold + 1e-6
    return score


def clusters(rows, vectors, threshold, *, views=None, edge=False, initial=()):
    """Form complete-link seeds, then check for corroborated splits."""
    valid = {i: v for i, vec in enumerate(vectors) if (v := normalized(vec)) is not None}
    if len(valid) < 2:
        return []

    def spans(i):
        row = rows[i]
        return row.get("spans") or [(row["start_ms"], row["end_ms"])]

    order = sorted(valid, key=lambda i: (spans(i)[0][0], i))
    matrix = np.stack([valid[i] for i in order])
    # DBSCAN seeds take part in all later comparisons and collision checks.
    # Preserve each independent track as evidence instead of replacing a
    # dense group by one average or assigning a facet of it twice.
    pinned = [i for group in initial for i in group]
    occupied = set(pinned)
    if len(occupied) != len(pinned) or not occupied <= valid.keys():
        raise ValueError("Invalid initial face memberships")
    order = pinned + [order[i] for i in _seed_order(matrix, threshold) if order[i] not in occupied]
    matrix = np.stack([valid[i] for i in order])
    groups: list[list[int]] = []
    intervals: list[list[tuple[int, int]]] = []
    leaders = np.empty(len(order), dtype=np.int32)
    offset = 0
    for group in initial:
        leaders[len(groups)] = offset
        groups.append(list(range(offset, offset + len(group))))
        # JSON delivers lists. Match the tuples used for insertion and
        # bisection when later observations join a DBSCAN group.
        intervals.append(sorted((a, b) for i in group for a, b in spans(i)))
        offset += len(group)
    # Bound pairwise similarity storage even on a long recording. A group must
    # match its first observation, then every other member, before admission.
    for base in range(offset, len(order), 64):
        stop = min(base + 64, len(order))
        block = matrix[base:stop] @ matrix[:stop].T
        for i in range(base, stop):
            times = spans(order[i])
            scores = block[i - base]
            if views and views[order[i]] is not None:
                # Limit refinement work in a crowded recording. A large set of
                # near ties is ambiguous, so leave those decisions to review.
                current = scores[:i]
                close = np.flatnonzero((current >= threshold - 0.08) & (current < threshold))
                if 0 < len(close) <= 32:
                    for k in close:
                        scores[k] = view_score(
                            scores[k], views[order[i]], views[order[k]], threshold
                        )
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
    groups = _reconcile(groups, intervals, matrix, threshold, edge=edge)
    matches = [
        sorted((order[j] for j in group), key=lambda i: (spans(i)[0][0], i))
        for group in groups
        if len(group) > 1
    ]
    return sorted(matches, key=lambda group: (-len(group), spans(group[0])[0][0], group[0]))


def compare(vectors, threshold, *, views=None):

    anchor = normalized(vectors[0])
    if anchor is None:
        return None
    scores = []
    for i, vec in enumerate(vectors[1:], 1):
        other = normalized(vec)
        if other is None:
            continue
        score = float(anchor @ other)
        if views:
            score = view_score(score, views[0], views[i], threshold)
        if score >= threshold:
            scores.append((score, i))
    return [i for _, i in sorted(scores, reverse=True)]


@cache
def face_models():
    import cv2

    if not ready("comparison"):
        raise ValueError("Missing weights")
    cv2.setNumThreads(2)
    detector = main_faces.detector()
    encoder = cv2.FaceRecognizerSF.create(str(BASE / "sface.onnx"), "")
    return detector, encoder


@cache
def face_window():
    # SFace returns a landmark-aligned 112 px crop. Fade distant background
    # without erasing the forehead or either side of the face.
    y, x = np.mgrid[:112, :112]
    r = ((x - 56) / 55) ** 2 + ((y - 59) / 62) ** 2
    return np.clip((1.18 - r) / 0.56, 0, 1).astype(np.float32)


def aligned_crop(image, face, detector, encoder, *, confirm=False):
    import cv2

    # Realign strongly tilted faces inside the measured region. Never switch
    # to another face if a second detection or a displaced center is present.
    dx, dy = face[6] - face[4], face[7] - face[5]
    tilt = float(np.degrees(np.arctan2(dy, dx)))
    crop = encoder.alignCrop(image, face)
    if confirm and abs(tilt) > 65:
        return None
    if confirm or 12 <= abs(tilt) <= 65:
        x, y, w, h = map(float, face[:4])
        center = (x + w / 2, y + h / 2)
        transform = cv2.getRotationMatrix2D(center, tilt, 128 / max(w, h))
        transform[:, 2] += np.array([112, 112]) - center
        patch = cv2.warpAffine(image, transform, (224, 224), borderMode=cv2.BORDER_REPLICATE)
        detector.setInputSize((224, 224))
        found = track_candidates(detector, patch)
        if found is not None and len(found) == 1:
            refined = found[0]
            center_error = np.linalg.norm(refined[:2] + refined[2:4] / 2 - 112)
            if center_error < 22 and 85 <= max(refined[2:4]) <= 170:
                crop = encoder.alignCrop(patch, refined)
                confirm = False
        if confirm:
            return None
    return crop


def sface_vector(crop, encoder):
    import cv2

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = face_window()
    # Remove broad spatial lighting changes from the auxiliary view only.
    # Preserve the full-color observation for the independent first embedding.
    gray -= cv2.GaussianBlur(gray, (0, 0), 9)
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


@cache
def edge_model():
    if not enhanced():
        return None
    if not ready("edgeface"):
        raise ValueError("Invalid EdgeFace weights")
    return edgeface.EdgeFace(BASE / edgeface.MODEL)


def recover_crop(image, box, detector, encoder):
    """Reacquire one measured subject locally if full-frame redetection missed it."""
    import cv2

    h, w = image.shape[:2]
    x, y, r, b = np.asarray(box, dtype=float) * [w, h, w, h]
    width, height = r - x, b - y
    if min(width, height) < 16:
        return None
    # Center the exact recorded region. A nearby, higher-scoring face cannot
    # substitute for the missing one, even in an old or lower-resolution index.
    scale = 128 / max(width, height)
    transform = np.array(
        [[scale, 0, 112 - scale * (x + r) / 2], [0, scale, 112 - scale * (y + b) / 2]]
    )
    patch = cv2.warpAffine(image, transform, (224, 224), borderMode=cv2.BORDER_REPLICATE)
    detector.setInputSize((224, 224))
    _, found = detector.detect(patch)
    if found is None or len(found) != 1:
        return None
    face = found[0]
    if face[-1] < 0.85:
        return None
    target = np.array([width, height]) * scale
    half = target / 2
    lo, hi = face[:2], face[:2] + face[2:4]
    if np.any(np.abs((lo + hi) / 2 - 112) > target * 0.14):
        return None
    common = np.maximum(0, np.minimum(hi, 112 + half) - np.maximum(lo, 112 - half)).prod()
    if common < 0.60 * (target.prod() + face[2:4].prod() - common):
        return None
    return encoder.alignCrop(patch, face)


def measured_crops(frame, detector, encoder, rows, indices, *, legacy=False):
    """Reacquire only the indexed YuNet observation on this decoded frame."""
    image, found = frame_faces(frame, detector_image(frame), detector)
    h, w = image.shape[:2]
    if found is None:
        found = ()
    detail = None
    for i in indices:
        # Reacquire the same measured box and landmarks. Abstain on ambiguous matches.
        matches = []
        for face in found:
            x, y, a, b = face[:4]
            observed = np.clip([x / w, y / h, (x + a) / w, (y + b) / h], 0, 1)
            if min(a, b) >= 16 and np.max(np.abs(observed - rows[i]["box"]["xyxy"])) < 0.003:
                matches.append(face)
        crop = None
        if len(matches) == 1:
            match = matches[0]
            small = min(match[2:4]) < 24
            source_image = image
            # A 32 px detection in a downscaled 4K shot can contain
            # far more detail than its detector crop. Reuse a single
            # larger decode for all the small faces at this timestamp.
            if min(match[2:4]) < 112 and max(frame.width, frame.height) > max(w, h):
                if detail is None:
                    detail = detector_image(frame, long_edge=2560)
                match = detailed_landmarks(match, image.shape, detail.shape)
                source_image = detail
            if min(match[2:4]) >= 24:
                crop = aligned_crop(source_image, match, detector, encoder, confirm=small)
        if crop is None and not legacy and len(matches) <= 1:
            if detail is None:
                detail = detector_image(frame, long_edge=2560)
            crop = recover_crop(detail, rows[i]["box"]["xyxy"], detector, encoder)
        if crop is None:
            continue
        yield i, crop


def faces(path, rows, *, legacy=False, density=False):
    import av

    detector, encoder = face_models()
    model = None if legacy else edge_model()
    pending = []
    primary = [None] * len(rows) if density else None

    def flush():
        if pending:
            ids, crops = zip(*pending, strict=True)
            encoded = model.embed_views(crops) if density else model.embed(crops)
            for i, vector in zip(ids, encoded, strict=True):
                vectors[i] = vector
            pending.clear()

    times: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        times.setdefault(row["start_ms"], []).append(i)
    vectors = [None] * len(rows)
    with av.open(path, options={"protocol_whitelist": "file"}) as source:
        video = source.streams.video[0]
        configure_scan(video)
        source.seek(int(min(times) / (1000 * video.time_base)), stream=video, backward=True)
        until = max(times)
        for frame in source.decode(video):
            ms = frame.pts * video.time_base.numerator * 1000 // video.time_base.denominator
            if ms > until:
                break
            if ms not in times:
                continue
            for i, crop in measured_crops(frame, detector, encoder, rows, times[ms], legacy=legacy):
                if primary is not None:
                    primary[i] = main_faces.encode(encoder, crop)
                if model is None:
                    if primary is None:
                        vectors[i] = sface_vector(crop, encoder)
                else:
                    pending.append((i, crop))
                    if len(pending) == edgeface.BATCH:
                        flush()
    flush()
    if primary is not None:
        return list(zip(primary, vectors, strict=True)), None
    return vectors, edgeface.THRESHOLD if model else 0.55


@cache
def voice_model(wespeaker=False):
    import sherpa_onnx as s

    if not ready("wespeaker" if wespeaker else "voice"):
        raise ValueError("Missing weights")
    config = s.SpeakerEmbeddingExtractorConfig(
        model=str(BASE / (WESPEAKER if wespeaker else "speaker.onnx")), num_threads=2
    )
    return s.SpeakerEmbeddingExtractor(config)


def voices(path, rows, *, wespeaker=False):
    encoder = voice_model(wespeaker) if wespeaker else voice_model()
    start = min(r["start_ms"] for r in rows)
    end = max(r["end_ms"] for r in rows)
    samples = audio_window(path, start, end)

    def vector(row):
        a, b = row["start_ms"] - start, row["end_ms"] - start
        if b - a < (800 if wespeaker else 1000):
            return None
        stream = encoder.create_stream()
        stream.accept_waveform(
            16000, samples[a * 16 : min(b, a + (30000 if wespeaker else 10000)) * 16]
        )
        stream.input_finished()
        return np.asarray(encoder.compute(stream)) if encoder.is_ready(stream) else None

    return [vector(row) for row in rows], 0.7 if wespeaker else 0.65


def _extract(kind, path, rows, *, extractor=None, voice_limit=10000):
    """Seek to sparse appearances. Keep only a bounded audio/video span in memory."""
    extract = extractor or {"face": faces, "voice": voices}[kind]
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
            # Each face uses one measured frame. The speaker encoder needs at most ten seconds.
            b = min(b, a + (voice_limit if kind == "voice" else 1))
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


def consensus(vectors, minimum, *, eligible=None):
    """Average unit vectors only when a clear majority agree within one track."""

    def pool(selected):
        if eligible is not None:
            eligible.extend(selected)
        return normalized(selected.mean(axis=0))

    if len(vectors) == 1:
        return vectors[0]
    valid = [v for vec in vectors if (v := normalized(vec)) is not None]
    if len(valid) <= len(vectors) // 2:
        return None
    matrix = np.stack(valid)
    affinity = matrix @ matrix.T
    if len(valid) > 3:
        # Additional views can outvote one bad measurement. A second
        # internally consistent pair or two equally good subsets is ambiguous.

        for size in range(len(valid), len(vectors) // 2, -1):
            sets = [
                group
                for group in combinations(range(len(valid)), size)
                if all(affinity[i, j] >= minimum for i, j in combinations(group, 2))
            ]
            if not sets:
                continue
            if len(sets) > 1:
                return None
            excluded = set(range(len(valid))) - set(sets[0])
            if any(affinity[i, j] >= minimum for i, j in combinations(excluded, 2)):
                return None
            return pool(matrix[list(sets[0])])
        return None
    # With at most three examples, two competing pairs indicate a bridge.
    pairs = np.argwhere(np.triu(affinity >= minimum, 1))
    if not len(pairs) or (len(valid) == 3 and len(pairs) == 2):
        return None
    return pool(matrix[np.unique(pairs)])


def speaker_windows(row):
    """Spread evidence across long isolated turns without crossing turn boundaries."""
    spans = [row["anchor"]] if "anchor" in row else row.get("spans")
    spans = spans or [(row["start_ms"], row["end_ms"])]
    longest = sorted(
        {(a, b) for a, b in spans if b - a >= 1000}, key=lambda span: (span[0] - span[1], span[0])
    )[:3]
    if not longest:
        return []
    # For a single sustained turn use disjoint parts of the same selected
    # interval. Prefer distinct turns when there are several.
    if len(longest) == 1:
        a, b = longest[0]
        if b - a >= 15000:
            width = min(10000, (b - a) // 3)
            starts = [a, (a + b - width) // 2, b - width]
            return [(start, start + width) for start in starts]
    return [(a, min(a + 10000, b)) for a, b in longest]


def representatives(kind, path, rows, *, views=None, wespeaker=False):
    """Pool up to five face views or three isolated speech windows in memory."""
    samples, counts = [], []
    for row in rows:
        if kind == "face":
            examples = row.get("examples", [row])[:5]
            samples.extend(examples)
            counts.append(len(examples))
            continue
        if wespeaker:
            spans = (
                [row["anchor"]]
                if "anchor" in row
                else row.get("spans") or [(row["start_ms"], row["end_ms"])]
            )
            windows = [(a, min(b, a + 30000)) for a, b in spans if b - a >= 800]
        else:
            windows = speaker_windows(row)
        samples.extend({"start_ms": a, "end_ms": b} for a, b in windows)
        counts.append(len(windows))
    if not samples:
        return [None] * len(rows), 0.65
    if wespeaker:
        from functools import partial

        vectors, threshold = _extract(
            kind, path, samples, extractor=partial(voices, wespeaker=True), voice_limit=30000
        )
    else:
        vectors, threshold = _extract(kind, path, samples)
    output = []
    start = 0
    for count in counts:
        group = vectors[start : start + count]
        if wespeaker:
            valid = [v for vec in group if (v := normalized(vec)) is not None]
            output.append(normalized(np.mean(valid, axis=0)) if valid else None)
            start += count
            continue
        if kind == "face":
            # Missing landmarks are not conflicting observations.
            group = [vec for vec in group if vec is not None]
        # Retain only mutually consistent views and only until this local
        # process exits. Rejected samples never get a second vote.
        selected = []
        output.append(
            consensus(
                group,
                0.40 if kind == "face" else 0.45,
                eligible=selected if views is not None else None,
            )
        )
        if views is not None:
            views.append(np.stack(selected) if len(selected) > 1 else None)
        start += count
    return output, threshold


def other_recordings(kind, rows, *, arc=False, wespeaker=False):
    """Decode each source separately. Independent recordings have no shared clock."""
    by_path: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_path.setdefault(row["path"], []).append(i)
    vectors = [None] * len(rows)
    views = [None] * len(rows)
    for path, indices in by_path.items():
        batch = [rows[i] for i in indices]
        gallery: list = []
        if arc:
            from tools import query_faces

            owners, samples = query_faces.observations(path, batch)
            encoded = query_faces.representatives(
                len(batch), owners, (v for v, _, _ in samples), 0.35
            )
            threshold = 0.50
        else:
            encoded, threshold = representatives(
                kind, path, batch, views=gallery if kind == "face" else None, wespeaker=wespeaker
            )
        for index, vector in zip(indices, encoded, strict=True):
            vectors[index] = vector
        for index, view in zip(indices, gallery, strict=False):
            views[index] = view
    # Keep the stronger grouping threshold when comparing independent sources.
    return compare(vectors, threshold, views=views)


def simultaneous(left, right):
    first = iter(left)
    span = next(first, None)
    for start, end in right:
        while span and span[1] <= start:
            span = next(first, None)
        if span and span[0] < end:
            return True
    return False


def matches(rows, vectors, threshold, mode, *, views=None, edge=False):
    if mode == "automatic":
        return clusters(rows, vectors, threshold, views=views, edge=edge)
    # Broaden suggestions only for a human to review. No automatic write uses this floor.
    review = threshold - 0.10
    if mode == "clusters":
        return clusters(rows, vectors, review, views=views)
    hits = compare(vectors, review, views=views)
    if not hits:
        return hits
    return [i for i in hits if not simultaneous(rows[0].get("spans", []), rows[i].get("spans", []))]


def automatic_faces(path, rows, *, main_only=False):
    """Run main's observation-level clustering and optionally reunite fragmented views."""
    from functools import partial

    samples, owners = [], []
    for i, row in enumerate(rows):
        seen = set()
        for view in row.get("examples", [row])[:5]:
            # Never manufacture a DBSCAN core by repeating an observation.
            if view["start_ms"] not in seen:
                seen.add(view["start_ms"])
                samples.append(view)
                owners.append(i)
    use_edge = not main_only and edge_model() is not None
    pairs, _ = _extract(
        "face",
        path,
        samples,
        extractor=partial(faces, density=True, legacy=not use_edge),
    )
    return group_observations(rows, owners, pairs, use_edge=use_edge)


def attach_supported_faces(rows, groups, edge, sface):
    """Match an isolated sighting to established, independent examples.

    Freeze both sets of representatives for the entire pass. A new member
    cannot recruit another member, and a simultaneous rival still counts.
    """
    assigned = {i for g in groups for i in g}
    pending = [
        i
        for i in range(len(rows))
        if i not in assigned and edge[i] is not None and sface[i] is not None
    ]
    if not pending or not any(len(g) >= 3 for g in groups):
        return groups
    # Include two-track groups in competition even though they cannot accept a match.
    anchors = []
    edge_centers = []
    sface_centers = []
    for j, group in enumerate(groups):
        if any(edge[i] is None or sface[i] is None for i in group):
            continue
        e = normalized(np.sum([edge[i] for i in group], axis=0))
        s = normalized(np.sum([sface[i] for i in group], axis=0))
        if e is None or s is None:
            continue
        anchors.append(j)
        edge_centers.append(e)
        sface_centers.append(s)
    if not anchors:
        return groups
    proposals = []
    ec, sc = np.stack(edge_centers), np.stack(sface_centers)
    for start in range(0, len(pending), 64):
        batch = pending[start : start + 64]
        similarity = np.stack([edge[i] for i in batch]) @ ec.T
        corroboration = np.stack([sface[i] for i in batch]) @ sc.T
        for i, es, ss in zip(batch, similarity, corroboration, strict=True):
            winner = int(es.argmax())
            e, s = float(es[winner]), float(ss[winner])
            j = anchors[winner]
            group = groups[j]
            if len(group) < 3 or e < 0.40 or s < 0.45:
                continue
            es[winner] = ss[winner] = -2
            if e - es.max() < 0.10 or s - ss.max() < 0.10:
                continue
            # Both encoders must agree on the same two independent tracks.
            support = 0
            for member in group:
                affinity = edge[i] @ edge[member]
                if affinity < 0.17:
                    break
                if affinity >= 0.38 and sface[i] @ sface[member] >= 0.40:
                    support += 1
            else:
                if support >= 2:
                    proposals.append((-(e + s), main_faces.spans(rows[i])[0][0], i, j))
    if not proposals:
        return groups
    result = [list(group) for group in groups]
    for _, _, i, j in sorted(proposals):
        group = result[j]
        if len(group) >= 1000 or not main_faces.disjoint(rows, [*group, i]):
            continue
        if all(edge[i] @ edge[k] >= 0.17 for k in group):
            group.append(i)
    for group in result:
        group.sort(key=lambda i: main_faces.spans(rows[i])[0][0])
    return sorted(result, key=lambda g: (-len(g), main_faces.spans(rows[g[0]])[0][0], g[0]))


def sufficient_coverage(edge, sface):
    """Outliers require direct support for every track and repeated support for 90%."""
    supported = (edge >= 0.30) & (sface >= 0.26)
    for side in (supported, supported.T):
        matches = np.count_nonzero(side, axis=1)
        if matches.min() == 0 or 10 * np.count_nonzero(matches < 2) > len(side):
            return False
    return True


def clear_choices(first, second, floors, margins, targets=None):
    """Find the same clear nearest neighbor in two normalized spaces, in blocks."""
    count = len(first) if targets is None else targets
    if not count:
        return
    for start in range(0, len(first), 64):
        left = first[start : start + 64] @ first[:count].T
        right = second[start : start + 64] @ second[:count].T
        for i, (a, b) in enumerate(zip(left, right, strict=True), start):
            if i < count:
                a[i] = b[i] = -2
            j = int(a.argmax())
            x, y = float(a[j]), float(b[j])
            if x < floors[0] or y < floors[1]:
                continue
            a[j] = b[j] = -2
            if x - a.max() >= margins[0] and y - b.max() >= margins[1]:
                yield i, j, x + y


def reconcile_speakers(rows, groups, primary, secondary):
    """Join reciprocal speaker matches without assuming a speaker count."""
    assigned = {i for group in groups for i in group}
    live = groups + [[i] for i in range(len(rows)) if i not in assigned]
    if not 2 <= len(live) <= 4096:
        return groups
    # ERes2Net returns a raw embedding for single turns. Cosine comparisons
    # require normalization before pooling, even for a single observation.
    signals = [[normalized(v) for v in bank] for bank in (primary, secondary)]
    centers = []
    complete = set(range(len(live)))
    for bank in signals:
        dimension = next((len(x) for x in bank if x is not None), None)
        if not dimension:
            return groups
        matrix = np.zeros((len(live), dimension), dtype=np.float32)
        for i, group in enumerate(live):
            valid = [bank[k] for k in group if bank[k] is not None]
            center = normalized(np.sum(valid, axis=0)) if valid else None
            if center is None or len(valid) != len(group):
                complete.discard(i)
            # Incomplete groups still compete in every available model.
            if center is not None:
                matrix[i] = center
        centers.append(matrix)
    # Several strongly matching turns can compete for the same established
    # speaker. A tie is safe to resolve only when every member independently
    # selects the same set, with a clear gap to every outside alternative.
    choices = {}
    for start in range(0, len(live), 64):
        blocks = [c[start : start + 64] @ c.T for c in centers]
        for i, (a, b) in enumerate(zip(*blocks, strict=True), start):
            if i not in complete:
                continue
            a[i] = b[i] = -2
            near = np.flatnonzero((a >= 0.50) & (b >= 0.40))
            if not 1 <= len(near) <= 16 or not ((a[near] >= 0.55) & (b[near] >= 0.50)).any():
                continue
            # Compare the weakest link against the strongest outside rival,
            # even if that rival overlaps or lacks evidence in one encoder.
            weak_a, weak_b = a[near].min(), b[near].min()
            a[near] = b[near] = -2
            if weak_a - a.max() >= 0.12 and weak_b - b.max() >= 0.12:
                choices[i] = tuple(sorted((i, *map(int, near))))
    result = list(live)
    for i, peers in choices.items():
        if i != peers[0] or not all(choices.get(k) == peers for k in peers):
            continue
        if len(peers) > 2 and not any(len(live[k]) > 1 for k in peers):
            continue
        members = [t for k in peers for t in live[k]]
        if len(members) > 1000 or not main_faces.disjoint(rows, members):
            continue
        if any(
            float(bank[k] @ center[other]) < floor
            for bank, center, floor in zip(signals, centers, (0.35, 0.30), strict=True)
            for current in peers
            for other in peers
            if other != current
            for k in live[current]
        ):
            continue
        result[i] = sorted(members)
        for other in peers[1:]:
            result[other] = []
    return sorted((g for g in result if len(g) >= 2), key=lambda g: (-len(g), g[0]))


def supported_profiles(rows, groups, edge, sface, *, multiple=()):
    """Match views using multiple local neighbors and independent group margins."""
    if not groups or len(rows) > 4096:
        return groups
    assigned = {i for group in groups for i in group}
    valid = {i for i in range(len(rows)) if edge[i] is not None and sface[i] is not None}
    active = [group for group in groups if valid.issuperset(group)]
    held = [group for group in groups if not valid.issuperset(group)]
    active.extend([i] for i in sorted(valid - assigned))
    matches = match_pose_groups(rows, active, edge, sface, isolated=True, multiple=multiple)
    return held + [g for g in matches if len(g) > 1]


def match_pose_groups(rows, active, edge, sface, *, isolated=False, multiple=()):
    """Check similar individual views when frontal views dilute a group average."""
    active = sorted(active, key=lambda g: -len(g))
    count = sum(len(g) > 1 for g in active)
    if not count or len(active) < 2:
        return active

    def templates(vectors):
        means = np.stack([np.mean([vectors[i] for i in g], axis=0) for g in active])
        return means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-6)

    # A center only proposes a candidate. Even overlapping rivals compete,
    # and the two encoders must independently prefer the same destination.
    first, second = templates(edge), templates(sface)
    if isolated:
        choices = {
            i: (j, score)
            for i, j, score in clear_choices(first, second, (0.39, 0.34), (0.045, 0.045), count)
            if i >= count and active[i][0] not in multiple
        }
        if multiple:
            choices.update(
                {
                    i: (j, score)
                    for i, j, score in clear_choices(
                        first, second, (0.40, 0.36), (0.08, 0.08), count
                    )
                    if i >= count and active[i][0] in multiple and len(active[j]) >= 3
                }
            )
    else:
        choices = {
            i: (j, score)
            for i, j, score in clear_choices(first, second, (0.46, 0.41), (0.09, 0.08), count)
        }

    def supported(a, b):
        def across(vectors):
            return np.stack([vectors[i] for i in a]) @ np.stack([vectors[i] for i in b]).T

        e, s = across(edge), across(sface)
        if isolated:
            # Off-angle singletons need the same two independent neighbors in
            # both models. This weaker rule must never combine whole groups.
            if len(a) != 1:
                return False
            if a[0] not in multiple:
                # An isolated measurement cannot form its own template.
                # Require a third neighbor before tolerating an outlier.
                votes = np.count_nonzero((e >= 0.38) & (s >= 0.32))
                if votes < 2 or e.mean() < 0.25 or s.mean() < 0.21:
                    return False
                return e.min() >= 0.17 or (len(b) >= 6 and e.min() >= 0.05 and votes >= 3)
            return (
                e.min() >= 0.17
                and e.mean() >= 0.27
                and s.mean() >= 0.24
                and np.count_nonzero((e >= 0.40) & (s >= 0.33)) >= 2
            )
        if e.min() < 0.10 or e.mean() < 0.30 or s.mean() < 0.26:
            return False
        # A later pose check must not bypass a failed outlier check.
        if e.min() < 0.17 and not sufficient_coverage(e, s):
            return False
        both = (e >= 0.53) & (s >= 0.40)
        return all(
            np.count_nonzero(side.any(axis=1)) >= min(2, len(side)) for side in (both, both.T)
        )

    result = [list(g) for g in active]
    # Resolve mutual group matches before assigning isolated tracks. Merging
    # a group later must never drop a singleton already assigned to it.
    ordered = sorted(choices.items(), key=lambda item: (item[0] >= count, -item[1][1]))
    for i, (j, _) in ordered:
        if i < count and (i < j or choices.get(j, (-1,))[0] != i):
            continue
        if not result[j] or len(result[j]) + len(active[i]) > 1000:
            continue
        members = result[j] + active[i]
        # Freeze original witnesses. New arrivals cannot recruit more tracks.
        if not main_faces.disjoint(rows, members) or not supported(active[i], active[j]):
            continue
        if len(result[j]) > len(active[j]) and not supported(active[i], result[j]):
            continue
        result[j] = sorted(members, key=lambda k: (main_faces.spans(rows[k])[0][0], k))
        result[i] = []
    return [g for g in result if g]


# Allow a softer cross-view match only after at least one group exists.
# Independent support and collision checks still apply. This does not
# change the threshold for linking two isolated tracks.
GROUP_EDGE_FLOOR = 0.40
GROUP_WEIGHTED_FLOOR = 0.375


def reconcile_views(rows, groups, edge, sface, *, expanded=True, groups_only=False):
    """Merge split appearances with direct support in both encoders, never a chain."""
    assigned = {i for g in groups for i in g}
    valid = {i for i in range(len(rows)) if edge[i] is not None and sface[i] is not None}
    held = [g for g in groups if not valid.issuperset(g)]
    active = [g for g in groups if valid.issuperset(g)]
    if not groups_only:
        active.extend([i] for i in sorted(valid - assigned))
    if not 2 <= len(active) <= 4096:
        return groups

    def time(i):
        return main_faces.spans(rows[i])[0][0], i

    minimum = GROUP_EDGE_FLOOR if expanded else 0.46
    median = GROUP_EDGE_FLOOR if expanded else 0.45
    weighted = GROUP_WEIGHTED_FLOOR if expanded else 0.425
    competing = GROUP_EDGE_FLOOR if expanded else 0.44
    direct = 0.40 if expanded else 0.42

    def join(a, b, *, dense=False):
        if max(len(a), len(b)) < 2 or len(a) + len(b) > 1000:
            return False
        if not main_faces.disjoint(rows, a + b):
            return False

        def cosine(vectors):
            return np.stack([vectors[i] for i in a]) @ np.stack([vectors[i] for i in b]).T

        ec, sc = cosine(edge), cosine(sface)
        # Direct similarities are not length-normalized group prototypes. One
        # exceptional pair must not compensate for an otherwise weak match.
        if np.median(ec) < median or sc.mean() < 0.32:
            return False
        both = (ec >= direct) & (sc >= 0.33)
        if dense or ec.min() < 0.17:
            # A single poor comparison can otherwise veto hundreds of
            # consistent ones. Require broad support, including for outliers.
            if not expanded or min(ec.shape) < 4 or np.count_nonzero(ec < 0.17) * 50 > ec.size:
                return False
            if np.count_nonzero(both) * 2 < ec.size:
                return False
            if not sufficient_coverage(ec, sc):
                return False
        for side, g in ((both, a), (both.T, b)):
            if np.count_nonzero(side.any(axis=1)) < min(2, len(g)):
                return False
        return True

    if groups_only:
        # A small, slightly closer match can otherwise occupy a time interval
        # that blocks many independent observations. Consider well-supported
        # groups first and check all members again after every union.
        large = [i for i, g in enumerate(active) if len(g) >= 4]
        if len(large) > 1:
            means = np.stack([np.mean([sface[k] for k in active[i]], axis=0) for i in large])
            proposals = []
            for start in range(0, len(large), 64):
                for n, scores in enumerate(means[start : start + 64] @ means.T, start):
                    candidates = np.flatnonzero(scores >= 0.32)
                    if len(candidates) > 64:
                        continue
                    i = large[n]
                    for m in candidates:
                        j = large[m]
                        weight = len(active[i]) * len(active[j])
                        if i < j and weight >= 64 and join(active[i], active[j], dense=True):
                            proposals.append((weight, i, j))
            # Competing, simultaneous destinations cannot support the same face.
            neighbors = {i: [] for i in large}
            for _, i, j in proposals:
                neighbors[i].append(j)
                neighbors[j].append(i)
            blocked = {
                i
                for i, candidates in neighbors.items()
                if len(candidates) > 8
                or not main_faces.disjoint(rows, [k for j in candidates for k in active[j]])
            }
            owner = {i: i for i in large}
            for _, i, j in sorted(proposals, reverse=True):
                a, b = owner[i], owner[j]
                if (
                    i in blocked
                    or j in blocked
                    or a == b
                    or not join(active[a], active[b], dense=True)
                ):
                    continue
                active[a] = sorted(active[a] + active[b], key=time)
                active[b] = []
                for k in large:
                    if owner[k] == b:
                        owner[k] = a
            active = [g for g in active if g]

    for _ in range(12):
        if len(active) < 2:
            break
        active.sort(key=lambda g: (-len(g), time(g[0])))
        e, s = [
            np.stack([np.mean([vectors[i] for i in g], axis=0) for g in active])
            for vectors in (edge, sface)
        ]
        largest = sum(len(g) > 1 for g in active)
        if not largest:
            break
        proposals = []
        ambiguous = set()
        for start in range(0, len(active), 64):
            scores = e[start : start + 64] @ e[:largest].T
            seconds = s[start : start + 64] @ s[:largest].T
            for i, (ec, sc) in enumerate(zip(scores, seconds, strict=True), start):
                # A near tie matters on either side, including later groups.
                # Otherwise the same faces merge differently in another shot order.
                ranked = 0.7 * ec + 0.3 * sc
                if i < largest:
                    ranked[i] = -2
                j = int(ranked.argmax())
                if ranked[j] < weighted or ec[j] < minimum or sc[j] < 0.32:
                    continue
                rivals = np.flatnonzero(ranked >= ranked[j] - 0.045)
                if len(rivals) > 8 or any(
                    k != j
                    and (
                        e[k] @ e[j] < competing
                        or s[k] @ s[j] < 0.32
                        or not main_faces.disjoint(rows, active[k] + active[j])
                    )
                    for k in rivals
                ):
                    ambiguous.add(i)
                    continue
                if j > i:
                    continue
                proposals.append((-float(ranked[j]), i, j))
        removed = set()
        targets = set()
        for _, i, j in sorted(proposals):
            if j in ambiguous or i in targets or j in removed or not join(active[i], active[j]):
                continue
            active[j] = sorted(active[j] + active[i], key=time)
            targets.add(j)
            removed.add(i)
        if not removed:
            break
        active = [g for i, g in enumerate(active) if i not in removed]
    active = match_pose_groups(rows, active, edge, sface)
    return sorted(held + [g for g in active if len(g) > 1], key=lambda g: (-len(g), time(g[0])))


def extend_face_groups(original, adjusted):
    """Only accept whole additions. A change in lighting must never split an existing match."""
    previous = {}
    for group in original:
        members = set(group)
        previous.update(dict.fromkeys(group, members))
    additions = []
    replaced = set()
    for group in adjusted:
        members = set(group)
        if all(previous.get(i, set()) <= members for i in group):
            additions.append(group)
            replaced.update(group)
    return [group for group in original if group[0] not in replaced] + additions


def conflicting_faces(tracks, usable):
    """Confirm contradictory measurements for separation only, never assignment."""
    if len(tracks) > 4096:
        return set()
    candidates = []
    for i, track in enumerate(tracks):
        if i in usable or len(track) != 2 or any(e is None for _, e in track):
            continue
        (a, b), (c, d) = track
        if b @ d <= 0.10 and a @ c <= 0.25:
            candidates.append(i)
    if not candidates:
        return set()

    references = [(k, s, e) for k in usable for s, e in tracks[k] if e is not None]
    if len(references) < 6:
        return set()
    owners, sface, edge = (np.stack(parts) for parts in zip(*references, strict=True))
    separate = set()
    for i in candidates:
        matches = []
        for s, e in tracks[i]:
            strong = (sface @ s >= 0.40) & (edge @ e >= 0.54)
            matches.append(set(owners[strong].tolist()))
        if min(map(len, matches)) >= 3 and matches[0].isdisjoint(matches[1]):
            separate.add(i)
    return separate


def group_observations(rows, owners, pairs, *, use_edge):
    observations = []
    tracks = [[] for _ in rows]
    alternate = [[] for _ in rows]
    retry = False
    for owner, (sface, edge) in zip(owners, pairs, strict=True):
        if sface is not None:
            observations.append((owner, sface))
            if isinstance(edge, edgeface.LightingPair):
                tracks[owner].append((sface, edge.original))
                alternate[owner].append((sface, edge.balanced))
                retry |= edge.original is not edge.balanced
            else:
                tracks[owner].append((sface, edge))
                alternate[owner].append((sface, edge))
    labels = main_faces.cluster_faces([v for _, v in observations])
    primary, trusted = main_faces.from_labels(rows, [i for i, _ in observations], labels)
    report = {
        "model": main_faces.NAME,
        "compared": sum(bool(track) for track in tracks),
        "primary": len(primary),
        "groups": primary,
        "usable": sorted(trusted),
    }
    if not use_edge:
        return report

    groups, usable, vectors, sface = group_tracks(rows, tracks, primary, rescue_three=not retry)
    if retry:
        adjusted, measured, lights, _ = group_tracks(rows, alternate, primary, rescue_three=True)
        groups = extend_face_groups(groups, adjusted)
    # Start with the established grouping. A softer comparison may only
    # extend whole groups, never remove a strong match or seed a weak pair.
    # Give independently supported groups priority over any lone track
    # that could preempt their match by occupying the same time interval.
    alternatives = (vectors, lights) if retry else (vectors,)
    for groups_only in (True, False):
        if groups_only and len(groups) < 2:
            continue
        for descriptors in alternatives:
            groups = reconcile_views(rows, groups, descriptors, sface, groups_only=groups_only)
    established = groups
    multiple = {i for i, t in enumerate(tracks) if len(t) > 1}
    groups = supported_profiles(rows, established, vectors, sface, multiple=multiple)
    if retry:
        # Use the same original witnesses for both lighting conditions.
        groups = extend_face_groups(
            groups, supported_profiles(rows, established, lights, sface, multiple=multiple)
        )
        usable.update(i for group in groups for i in group if i in measured)
    # Missing measurements still freeze their groups. A measured contradiction
    # can stand alone without holding the rest of a prior automatic group back.
    usable.update(conflicting_faces(tracks, usable))
    report["groups"] = sorted(
        groups, key=lambda g: (-len(g), main_faces.spans(rows[g[0]])[0][0], g[0])
    )
    report["model"] += " + EdgeFace Base"
    report["usable"] = sorted(usable)
    return report


def group_tracks(rows, tracks, primary, *, rescue_three):
    vectors, views, sface_means = [], [], []
    for track in tracks:
        selected = []
        evidence = [v for _, v in track if v is not None]
        representative = consensus(evidence, 0.40, eligible=selected)
        # When a turn weakens one comparison, require independent support
        # for every pair, including the two endpoints of a three-view track.
        if (
            representative is None
            and 2 <= len(track) <= (3 if rescue_three else 2)
            and len(evidence) == len(track)
            and all(
                evidence[i] @ evidence[j] >= 0.28 and track[i][0] @ track[j][0] >= 0.46
                for i, j in combinations(range(len(track)), 2)
            )
        ):
            selected.extend(evidence)
            representative = normalized(np.sum(evidence, axis=0))
        vectors.append(representative)
        views.append(np.stack(selected) if len(selected) > 1 else None)
        sface_means.append(normalized(np.sum([v for v, _ in track], axis=0)) if track else None)

    # An unusable second opinion must not move a subset of a reliable first-pass group.
    held, seeds = [], []
    for group in primary:
        if any(vectors[i] is None for i in group):
            held.append(group)
            for i in group:
                vectors[i] = None
            continue
        # A chain with strongly conflicting endpoints needs independent regrouping.
        members = np.stack([vectors[i] for i in group])
        if (members @ members.T).min() >= 0.25:
            seeds.append(group)
    result = clusters(rows, vectors, edgeface.THRESHOLD, views=views, edge=True, initial=seeds)
    # Two isolated sightings have no third observation to confirm a link.
    # Require agreement from both encoders or multiple independent view pairs.
    groups = list(held)
    for group in result:
        if len(group) == 2:
            a, b = group
            if sface_means[a] is None or sface_means[b] is None:
                continue
            if (
                float(sface_means[a] @ sface_means[b]) < 0.36
                and view_score(0.50, views[a], views[b], edgeface.THRESHOLD) < edgeface.THRESHOLD
            ):
                continue
        groups.append(group)
    supported = attach_supported_faces(rows, groups, vectors, sface_means)
    confirmed = reconcile_views(rows, supported, vectors, sface_means, expanded=False)
    usable = {i for i, v in enumerate(vectors) if v is not None} | {
        i for group in held for i in group
    }
    return confirmed, usable, vectors, sface_means


def corroborate_speakers(rows, primary, vectors, secondary):
    """Recover split turns only when both models support the complete group."""
    chosen = {i: set(group) for group in primary for i in group}
    for group in secondary:
        members = set(group)
        if any(not chosen.get(i, set()) <= members for i in group):
            continue
        if any(vectors[i] is None for i in group) or not main_faces.disjoint(rows, group):
            continue
        # Each member must match the other voices without counting itself.
        matrix = np.stack([vectors[i] for i in group])
        others = matrix.sum(axis=0) - matrix
        floor = 0.50 if len(group) == 2 else 0.40
        lengths = np.linalg.norm(others, axis=1)
        if (lengths < 1e-6).any() or (
            np.einsum("ij,ij->i", matrix, others) < floor * lengths
        ).any():
            continue
        for i in group:
            chosen[i] = members
    return sorted(
        [sorted(g) for i, g in chosen.items() if i == min(g)],
        key=lambda g: (-len(g), g[0]),
    )


if __name__ == "__main__":
    kind, path = sys.argv[1:3]
    mode = sys.argv[3] if len(sys.argv) > 3 else "anchor"
    rows = json.load(sys.stdin)
    if mode == "other-recordings":
        if not 2 <= len(rows) <= 65 or kind not in ("face", "voice"):
            raise ValueError("Invalid comparison")
        print(
            json.dumps(
                other_recordings(
                    kind,
                    rows,
                    arc=kind == "face" and "--query-decompose" in sys.argv[4:],
                    wespeaker=kind == "voice" and "--wespeaker" in sys.argv[4:],
                )
            )
        )
        sys.exit(0)
    limit = 50000 if mode == "automatic" else 512
    if not 0 < len(rows) <= limit or mode not in ("automatic", "clusters", "anchor"):
        raise ValueError("Invalid window")
    if kind == "face" and "--query-decompose" in sys.argv[4:]:
        from tools import query_faces

        detailed = "--report" in sys.argv[4:]
        report = query_faces.compare(path, rows, mode, ingest=not detailed)
        print(json.dumps(report if detailed else report["groups"]))
        sys.exit(0)
    if kind == "face" and mode == "automatic":
        report = automatic_faces(path, rows, main_only="--main-only" in sys.argv[4:])
        print(json.dumps(report if "--report" in sys.argv[4:] else report["groups"]))
        sys.exit(0)
    gallery: list | None = [] if kind == "face" else None
    vectors, threshold = representatives(
        kind, path, rows, views=gallery, wespeaker=kind == "voice" and "--wespeaker" in sys.argv[4:]
    )
    edge = kind == "face" and edge_model() is not None
    result = matches(rows, vectors, threshold, mode, views=gallery, edge=edge)
    if (
        kind == "voice"
        and mode == "automatic"
        and "--corroborate" in sys.argv[4:]
        and "--wespeaker" in sys.argv[4:]
    ):
        other, cutoff = representatives("voice", path, rows)
        result = corroborate_speakers(rows, result, vectors, clusters(rows, other, cutoff))
        result = reconcile_speakers(rows, result, vectors, other)
    if kind == "face" and sys.argv[4:] == ["--report"]:
        result = {
            "groups": result,
            "usable": [i for i, vector in enumerate(vectors) if vector is not None],
            "model": "EdgeFace Base" if edge else "SFace",
        }
    print(json.dumps(result))
