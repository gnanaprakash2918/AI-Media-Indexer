"""Recording-local port of query-decompose d85a5952. No biometric persistence."""

import hashlib
from functools import cache
from pathlib import Path

import numpy as np

from src.indexer.media.video import configure_scan
from tools import main_faces
from tools.edgeface import BATCH, OnnxModel

ROOT = Path.home() / ".insightface" / "models" / "buffalo_l"
DETECTOR = "det_10g.onnx"
RECOGNIZER = "w600k_r50.onnx"
CHECKSUMS = {
    DETECTOR: "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    RECOGNIZER: "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
}
# Five ArcFace landmarks in the aligned 112 pixel coordinate system.
TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)
NAME = "ArcFace + HDBSCAN"


@cache
def model(name):
    path = ROOT / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUMS[name]:
            raise ValueError("Incorrect buffalo_l weights")
    return OnnxModel(path)


def detect(image):
    """Decode SCRFD's three two-anchor feature maps in source coordinates."""
    import cv2

    h, w = image.shape[:2]
    scale = 640 / max(w, h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    data = cv2.dnn.blobFromImage(canvas, 1 / 128, (640, 640), (127.5,) * 3, swapRB=True)
    heads = model(DETECTOR).outputs(data)
    candidates = []
    for level, stride in enumerate((8, 16, 32)):
        scores = heads[level].reshape(-1)
        ids = np.flatnonzero(scores >= 0.5)
        if not len(ids):
            continue
        y, x = np.divmod(ids // 2, 640 // stride)
        center = np.column_stack((x, y)) * stride
        extents = heads[level + 3][ids] * stride
        corners = np.column_stack((center - extents[:, :2], center + extents[:, 2:])) / scale
        corners = np.clip(corners, 0, [w, h, w, h])
        points = (heads[level + 6][ids].reshape(-1, 5, 2) * stride + center[:, None, :]) / scale
        candidates.append(np.column_stack((corners, points.reshape(-1, 10), scores[ids])))
    if not candidates:
        return []
    faces = np.vstack(candidates)
    faces = faces[np.isfinite(faces).all(axis=1)]
    rects = faces[:, :4].copy()
    rects[:, 2:] -= rects[:, :2]
    keep = cv2.dnn.NMSBoxes(rects.tolist(), faces[:, -1].tolist(), 0.499, 0.4)
    return [faces[i] for i in np.asarray(keep).reshape(-1) if min(rects[i, 2:]) >= 12]


def transform(landmarks):
    """Fit one orientation-preserving similarity, without landmark outlier sampling."""
    source = np.asarray(landmarks, dtype=np.float64)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        return None
    centered = source - source.mean(axis=0)
    total = np.sum(centered**2)
    if total < 1e-6:
        return None
    a, b = centered.T @ (TEMPLATE - TEMPLATE.mean(axis=0)) / total
    x, y = a[0] + b[1], a[1] - b[0]
    matrix = np.array([[x, -y], [y, x]])
    shift = TEMPLATE.mean(axis=0) - matrix @ source.mean(axis=0)
    if np.mean((source @ matrix.T + shift - TEMPLATE) ** 2) > 100:
        return None
    return np.column_stack((matrix, shift))


def overlaps(faces, box):
    return any(
        (np.minimum(face[2:4], box[2:]) - np.maximum(face[:2], box[:2]) > 0).all() for face in faces
    )


def choose(faces, box):
    """Abstain on competing nearby detections, including in dense shots."""
    ranked = []
    bounds = np.asarray(box)
    for face in faces:
        left = np.maximum(face[:2], bounds[:2])
        right = np.minimum(face[2:4], bounds[2:])
        overlap = np.maximum(right - left, 0).prod()
        union = np.prod(face[2:4] - face[:2]) + np.prod(bounds[2:] - bounds[:2]) - overlap
        if union > 0:
            ranked.append((overlap / union, face))
    ranked.sort(key=lambda x: -x[0])
    if (
        not ranked
        or ranked[0][0] < 0.42
        or (len(ranked) > 1 and ranked[1][0] >= ranked[0][0] - 0.14)
    ):
        return None
    return ranked[0][1]


def prepare(crops):
    data = np.asarray(crops)
    if (
        data.dtype != np.uint8
        or data.shape != (len(crops), 112, 112, 3)
        or not 1 <= len(data) <= BATCH
    ):
        raise ValueError("Invalid buffalo_l input")
    rgb = data[:, :, :, ::-1].transpose(0, 3, 1, 2)
    return np.ascontiguousarray((rgb.astype(np.float32) - 127.5) / 127.5)


def embed(crops):
    from tools.track_compare import normalized

    raw = model(RECOGNIZER).outputs(prepare(crops))[0]
    if raw.shape != (len(crops), 512):
        raise ValueError("Unexpected ArcFace outputs")
    return [normalized(v) for v in raw]


def side_view(landmarks):
    # Project nose offset onto the eye line so head roll alone does not
    # trigger another inference. This is a sampling hint, never a vote.
    a, b, nose = landmarks[:3]
    axis = b - a
    return abs((nose - (a + b) / 2) @ axis) > 0.18 * (axis @ axis)


def appearance_vectors(crops, profiles):
    """Retry uneven lighting or off-center poses without creating extra witnesses."""
    from tools.edgeface import balance_lighting
    from tools.track_compare import normalized

    originals = embed(crops)
    images = np.asarray(crops)
    balanced = balance_lighting(images)
    retry = np.flatnonzero(np.asarray(profiles) | np.any(balanced != images, axis=(1, 2, 3)))
    if len(retry):
        mirrors = embed(balanced[retry, :, ::-1])
        for i, mirror in zip(retry, mirrors, strict=True):
            vector = originals[i]
            if vector is not None and mirror is not None and vector @ mirror >= 0.40:
                originals[i] = normalized(vector + mirror)
    return originals


def extract(path, rows):
    import av
    import cv2

    from tools.local_tracks import detector_image

    cv2.setNumThreads(2)
    by_time = {}
    for i, r in enumerate(rows):
        by_time.setdefault(r["start_ms"], []).append(i)
    from tools.main_faces import encode
    from tools.track_compare import edge_model, face_models, measured_crops

    detector, encoder = face_models()
    edge = edge_model()
    if edge is None:
        raise ValueError("Missing secondary face encoder")
    result = [(None, None, None)] * len(rows)
    pending = []

    def flush():
        if pending:
            indices, crops, profiles = zip(*pending, strict=True)
            for i, v, e, crop in zip(
                indices,
                appearance_vectors(crops, profiles),
                edge.embed_views(crops),
                crops,
                strict=True,
            ):
                result[i] = (v, encode(encoder, crop), e)
            pending.clear()

    with av.open(path, options={"protocol_whitelist": "file"}) as source:
        stream = source.streams.video[0]
        configure_scan(stream)
        source.seek(int(min(by_time) / (1000 * stream.time_base)), stream=stream, backward=True)
        stop = max(by_time)
        for frame in source.decode(stream):
            if frame.pts is None:
                continue
            ms = round(frame.pts * stream.time_base * 1000)
            if ms > stop:
                break
            if ms not in by_time:
                continue
            image = detector_image(frame, long_edge=2560)
            h, w = image.shape[:2]
            found = detect(image)
            used = set()
            matches = []
            conflict = set()
            missed = []
            for i in by_time[ms]:
                box = np.asarray(rows[i]["box"]["xyxy"]) * [w, h, w, h]
                match = choose(found, box)
                if match is None:
                    # A missed SCRFD detection can still have a reliable
                    # indexed box in an earlier YuNet recording.
                    if not overlaps(found, box):
                        missed.append(i)
                    continue
                if id(match) in used:
                    conflict.add(id(match))
                used.add(id(match))
                matches.append((i, match))
            if missed:
                for i, crop in measured_crops(frame, detector, encoder, rows, missed):
                    pending.append((i, crop, False))
                    if len(pending) == BATCH:
                        flush()
            for i, match in matches:
                if id(match) in conflict:
                    continue
                landmarks = match[4:14].reshape(5, 2)
                matrix = transform(landmarks)
                if matrix is None:
                    continue
                profile = side_view(landmarks)
                pending.append((i, cv2.warpAffine(image, matrix, (112, 112)), profile))
                if len(pending) == BATCH:
                    flush()
    flush()
    return result, 0.50


def density(data):
    from hdbscan import HDBSCAN
    from sklearn.metrics.pairwise import cosine_distances

    distances = cosine_distances(np.asarray(data, dtype=np.float64))
    return HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        cluster_selection_epsilon=0.3,
        metric="precomputed",
        allow_single_cluster=True,
    ).fit_predict(distances)


def average(data):
    from sklearn.cluster import AgglomerativeClustering

    return AgglomerativeClustering(
        n_clusters=None, distance_threshold=0.50, metric="cosine", linkage="average"
    ).fit_predict(data)


def gallery(rows, keys, data):
    """Use the branch's running nearest gallery for ingestion or large inputs."""
    from tools.track_compare import normalized

    centers = np.empty_like(data)
    groups = []
    for i, key in enumerate(keys):
        scores = centers[: len(groups)] @ data[i]
        winner = int(scores.argmax()) if len(groups) else -1
        if (
            winner >= 0
            and scores[winner] >= 0.55
            and len(groups[winner]) < 1000
            and main_faces.disjoint(rows, groups[winner] + [key])
        ):
            groups[winner].append(key)
            centers[winner] = normalized(centers[winner] + data[i])
        else:
            centers[len(groups)] = data[i]
            groups.append([key])
    return [group for group in groups if len(group) > 1]


def group_vectors(rows, vectors, *, ingest=False):
    from tools.track_compare import normalized

    clean = {i: v for i, vec in enumerate(vectors) if (v := normalized(vec)) is not None}
    keys = sorted(clean, key=lambda i: (main_faces.spans(rows[i])[0][0], i))
    report = {
        "model": NAME,
        "groups": [],
        "compared": len(keys),
        "usable": sorted(keys),
        "primary": 0,
    }
    if len(keys) < 2:
        return report
    data = np.stack([clean[i] for i in keys])
    if ingest or len(keys) > 4096:
        groups = gallery(rows, keys, data)
        report["model"] = "ArcFace + gallery"
    else:
        labels = density(data)
        if np.count_nonzero(labels < 0) > len(keys) / 2:
            labels = average(data)
            report["model"] = "ArcFace + average linkage"
        groups = []
        for label in np.unique(labels):
            if label < 0:
                continue
            ids = np.flatnonzero(labels == label)
            if len(ids) < 2:
                continue
            members = [keys[i] for i in ids]
            # Density can chain unrelated observations into a single cluster.
            # Require direct member support before accepting the whole set.
            block = data[ids]
            others = block.sum(axis=0) - block
            support = 0.50 if len(ids) == 2 else 0.40
            if (
                len(ids) <= 1000
                and main_faces.disjoint(rows, members)
                and (
                    np.einsum("ij,ij->i", block, others) > support * np.linalg.norm(others, axis=1)
                ).all()
            ):
                groups.append(members)
            else:
                groups.extend(gallery(rows, members, block))
    report["groups"] = sorted(
        groups, key=lambda g: (-len(g), main_faces.spans(rows[g[0]])[0][0], g[0])
    )
    report["primary"] = len(groups)
    return report


def combine(rows, established, candidates, vectors):
    """Extend whole recording-local groups with independent ArcFace evidence."""
    from collections import defaultdict
    from itertools import combinations

    assigned = {i for g in established for i in g}
    anchors = list(established) + [[i] for i in range(len(rows)) if i not in assigned]
    owner = {i: k for k, g in enumerate(anchors) for i in g}
    proposals = []
    for group in candidates:
        by_anchor = defaultdict(list)
        for i in group:
            if vectors[i] is not None:
                by_anchor[owner[i]].append(i)
        # Bound large components to a star around their most representative
        # observation. Keep the same cross-group and collision checks.
        if len(by_anchor) > 64:
            ids = [i for members in by_anchor.values() for i in members]
            data = np.stack([vectors[i] for i in ids])
            pivot = owner[ids[int(np.argmax(data @ data.mean(axis=0)))]]
            pairs = [(pivot, k) for k in sorted(by_anchor) if k != pivot]
        else:
            pairs = combinations(sorted(by_anchor), 2)
        for a, b in pairs:
            left, right = by_anchor[a], by_anchor[b]
            cross = np.stack([vectors[i] for i in left]) @ np.stack([vectors[i] for i in right]).T
            if min(len(anchors[a]), len(anchors[b])) > 1:
                both = cross >= 0.45
                if any(side.any(axis=1).sum() < 2 for side in (both, both.T)):
                    continue
            elif cross.max() < 0.5:
                continue
            proposals.append((-float(cross.max()), a, b))

    active = list(anchors)
    roots = list(range(len(anchors)))

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    def matrix(group):
        valid = [vectors[i] for i in group if vectors[i] is not None]
        return np.stack(valid) if valid else None

    for _, a, b in sorted(proposals):
        i, j = root(a), root(b)
        if i == j or len(active[i]) + len(active[j]) > 1000:
            continue
        union = active[i] + active[j]
        if not main_faces.disjoint(rows, union):
            continue
        x, y = matrix(active[i]), matrix(active[j])
        if x is None or y is None:
            continue
        cross = x @ y.T
        if cross.mean() < 0.30 or cross.min() < 0.08:
            continue
        if np.max(cross, axis=1).min() < 0.25 or np.max(cross, axis=0).min() < 0.25:
            continue
        active[i] = union
        active[j] = []
        roots[j] = i

    def time(i):
        return main_faces.spans(rows[i])[0][0], i

    return sorted(
        [sorted(g, key=time) for g in active if len(g) > 1], key=lambda g: (-len(g), time(g[0]))
    )


def supported_seeds(groups, vectors):
    """A pair alone has no independent witnesses. Check it against ArcFace."""
    vetted = []
    for group in groups:
        if len(group) == 2:
            x, y = (vectors[i] for i in group)
            if x is not None and y is not None and x @ y < 0.40:
                continue
        vetted.append(group)
    return vetted


def representatives(count, owners, observations, threshold):
    from tools.track_compare import consensus

    tracks = [[] for _ in range(count)]
    for i, v in zip(owners, observations, strict=True):
        if v is not None:
            tracks[i].append(v)
    return [consensus(t, threshold) if t else None for t in tracks]


def refine(rows, groups, vectors, owners, measurements):
    """Test pose changes with ArcFace against the mean of two independent scores."""
    from collections import Counter

    from tools.track_compare import normalized, reconcile_views, supported_profiles

    if not groups or len(rows) > 4096:
        return groups
    joined = []
    for _, s, e in measurements:
        other = getattr(e, "balanced", e)
        joined.append(
            normalized(np.concatenate((s, other))) if s is not None and other is not None else None
        )
    companion = representatives(len(rows), owners, joined, 0.4)
    for groups_only in (True, False):
        groups = reconcile_views(rows, groups, vectors, companion, groups_only=groups_only)
    multiple = {i for i, n in Counter(owners).items() if n > 1}
    return supported_profiles(rows, groups, vectors, companion, multiple=multiple)


def consistent(group, banks):
    """Require each track to match the other tracks, excluding its own vote."""
    if not 3 <= len(group) <= 1000:
        return False
    votes = np.zeros((len(group), len(group)), dtype=np.uint8)
    for bank in banks:
        if any(bank[i] is None for i in group):
            return False
        data = np.stack([bank[i] for i in group])
        votes += (data @ data.T) >= 0.25
        peers = data.sum(axis=0) - data
        if not (np.einsum("ij,ij->i", data, peers) > 0.40 * np.linalg.norm(peers, axis=1)).all():
            return False
    # Two equally sized, unrelated sets can each fit a pooled template.
    # Require two encoders to confirm direct links to most other members.
    np.fill_diagonal(votes, 0)
    return bool((2 * np.count_nonzero(votes >= 2, axis=1) > len(group) - 1).all())


def join_profiles(rows, active, banks):
    """Match coherent groups across poses with support in every encoder."""
    from itertools import combinations

    from tools.track_compare import normalized, sufficient_coverage

    def supported(a, b):
        if len(a) + len(b) > 1000 or not main_faces.disjoint(rows, a + b):
            return False
        scores = []
        for bank in banks:
            left = np.stack([bank[k] for k in a])
            right = np.stack([bank[k] for k in b])
            cross = left @ right.T
            if cross.min() < 0.10 or cross.mean() < 0.30:
                return False
            scores.append(cross)
        arc, sface, edge = scores
        return sufficient_coverage(arc, (sface + edge) / 2) and consistent(a + b, banks)

    for _ in range(12):
        if len(active) < 2:
            break
        centers = [
            np.stack([normalized(np.sum([bank[k] for k in g], axis=0)) for g in active])
            for bank in banks
        ]
        scores = np.minimum.reduce([bank @ bank.T for bank in centers])
        np.fill_diagonal(scores, -1)
        blocked = set()
        for i, row in enumerate(scores):
            # Two indistinguishable candidates that cannot be the same
            # person must not be resolved by their position in the list.
            rivals = np.flatnonzero(row >= max(0.50, row.max() - 0.045))
            if (row >= 0.50).sum() > 16 or (
                len(rivals) > 1
                and (
                    not main_faces.disjoint(rows, [k for j in rivals for k in active[j]])
                    or any(scores[a, b] < 0.40 for a, b in combinations(rivals, 2))
                )
            ):
                blocked.add(i)
        candidates = [
            (-scores[i, j], i, j)
            for i, j in zip(*np.where(np.triu(scores, 1) >= 0.50), strict=True)
            if i not in blocked and j not in blocked and supported(active[i], active[j])
        ]
        if not candidates:
            break
        busy = set()
        for _, i, j in sorted(candidates):
            if i in busy or j in busy:
                continue
            active[i] = active[i] + active[j]
            active[j] = []
            busy.update((i, j))
        active = [g for g in active if g]
    return active


def regroup_profiles(rows, groups, previous, owners, measurements, vectors):
    """Recheck prior groups before fresh links can reserve a conflicting time span."""
    if len(rows) > 4096 or not any(len(g) >= 3 for g in previous + groups):
        return groups
    sface = representatives(len(rows), owners, (s for _, s, _ in measurements), 0.35)
    balanced = (getattr(e, "balanced", e) for _, _, e in measurements)
    edge = representatives(len(rows), owners, balanced, 0.40)
    banks = (vectors, sface, edge)
    anchors = []
    for group in previous:
        # A measured contradiction is allowed to stand alone. It must
        # never supply a vote in an appearance template.
        members = [i for i in group if all(bank[i] is not None for bank in banks)]
        if consistent(members, banks) and main_faces.disjoint(rows, members):
            anchors.append(members)
    # First-time indexing has no previous memberships. Give complete fresh
    # groups the same cross-pose checks, without recycling anyone's vote.
    reserved = {i for g in anchors for i in g}
    for group in groups:
        if (
            reserved.isdisjoint(group)
            and consistent(group, banks)
            and main_faces.disjoint(rows, group)
        ):
            anchors.append(group)
            reserved.update(group)
    if not anchors:
        return groups
    joined = join_profiles(rows, anchors, banks)
    covered = {i for g in joined for i in g}
    unaffected = [g for g in groups if covered.isdisjoint(g)]
    return combine(rows, joined + unaffected, groups, vectors)


def fuse(rows, owners, measurements, *, ingest=False):
    from tools.track_compare import group_observations

    previous = {}
    for i, row in enumerate(rows):
        if "prior" in row:
            previous.setdefault(row["prior"], []).append(i)
    previous = [g for g in previous.values() if len(g) > 1]

    vectors = representatives(len(rows), owners, (v for v, _, _ in measurements), 0.35)
    compared = {
        i
        for i, (v, s, _) in zip(owners, measurements, strict=True)
        if v is not None or s is not None
    }

    def evidence(samples, arc):
        pairs = [(s, e) for _, s, e in samples]
        base = group_observations(rows, owners, pairs, use_edge=True)
        return base["groups"], set(base["usable"]) | {i for i, v in enumerate(arc) if v is not None}

    baseline, usable = evidence(measurements, vectors)
    # A single unmeasured member freezes its old automatic group at write time.
    # Do not let its other members bridge two otherwise independent proposals.
    # Repeat descriptor clustering only, without decoding or running a model again.
    held = {i for g in previous if not usable.issuperset(g) for i in g}
    if held & usable:
        vectors = [None if i in held else v for i, v in enumerate(vectors)]
        measurements = [
            (None, None, None) if i in held else sample
            for i, sample in zip(owners, measurements, strict=True)
        ]
        baseline, usable = evidence(measurements, vectors)
    reference = group_vectors(rows, vectors, ingest=ingest)
    seeds = supported_seeds(baseline, vectors)
    groups = combine(rows, seeds, reference["groups"], vectors)
    groups = refine(rows, groups, vectors, owners, measurements)
    # Treat earlier automatic links as proposals only. They get the same
    # independent member support, time and outlier checks as a fresh match.
    if previous:
        groups = combine(rows, groups, previous, vectors)
    groups = regroup_profiles(rows, groups, previous, owners, measurements, vectors)
    return {
        "model": reference["model"],
        "primary": reference["primary"],
        "groups": groups,
        "usable": sorted(usable),
        "compared": len(compared),
    }


def compare(path, rows, mode, *, ingest=False):
    from tools.track_compare import _extract, matches

    selected = []
    owners = []
    for i, row in enumerate(rows):
        seen = set()
        for view in row.get("examples", [row])[:5]:
            if view["start_ms"] not in seen:
                selected.append(view)
                owners.append(i)
                seen.add(view["start_ms"])
    if not selected:
        raise ValueError("No measured observations")
    samples, _ = _extract("face", path, selected, extractor=extract)
    if mode == "automatic":
        return fuse(rows, owners, samples, ingest=ingest)
    vectors = representatives(len(rows), owners, (v for v, _, _ in samples), 0.35)
    return {
        "groups": matches(rows, vectors, 0.5, mode),
        "usable": [i for i, v in enumerate(vectors) if v is not None],
        "model": "ArcFace",
    }
