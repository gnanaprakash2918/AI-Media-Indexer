"""main e92a78c FaceManager SFace descriptors and Euclidean DBSCAN for video."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

NAME = "SFace + DBSCAN"
EPS = 0.5
MIN_SAMPLES = 3


def detector():
    import cv2

    from tools.track_models import BASE

    return cv2.FaceDetectorYN.create(str(BASE / "yunet.onnx"), "", (320, 320), 0.6, 0.3, 5000)


def encode(recognizer, aligned):
    """One raw, landmark-aligned observation in main's sface_v2_128d_l2 space."""
    vector = recognizer.feature(aligned).reshape(-1).astype(np.float64)
    norm = np.linalg.norm(vector)
    if vector.shape != (128,) or not np.isfinite(norm) or norm < 1e-9:
        return None
    return vector / (norm + 1e-9)


def bounded_labels(matrix, batch=32):
    """Exact DBSCAN for min_samples=3 without retaining quadratic neighborhoods.

    With self included, a non-core point has at most one other neighbor.
    It cannot connect two cores. Thus the clusters are exactly the connected
    components with at least three points, ordered by their first core.
    """
    n = len(matrix)
    parent = np.arange(n)
    counts = np.ones(n, dtype=np.int64)
    norms = np.einsum("ij,ij->i", matrix, matrix)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, n, batch):
        stop = min(n, start + batch)
        dist = -2 * (matrix[start:stop] @ matrix[:stop].T)
        dist += norms[:stop]
        dist += norms[start:stop, None]
        for i, row in enumerate(dist, start):
            neighbors = np.flatnonzero(row[:i] <= EPS * EPS)
            if not len(neighbors):
                continue
            counts[i] += len(neighbors)
            counts[neighbors] += 1
            leader = root(neighbors[0])
            parent[i] = leader
            for j in np.unique(parent[neighbors]):
                parent[root(j)] = leader
    roots = [root(i) for i in range(n)]
    ids = {}
    for i in np.flatnonzero(counts >= MIN_SAMPLES):
        ids.setdefault(roots[i], len(ids))
    return np.asarray([ids.get(r, -1) for r in roots], dtype=np.int64)


def cluster_faces(encodings):
    if not len(encodings):
        return np.empty(0, dtype=np.int64)
    data = np.vstack([np.asarray(v, dtype=np.float64) for v in encodings])
    if len(data) > 4096:
        return bounded_labels(data)
    from sklearn.cluster import DBSCAN

    return DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, metric="euclidean").fit_predict(data)


def spans(row):
    return row.get("spans") or [(row["start_ms"], row["end_ms"])]


def disjoint(rows, members):
    intervals = sorted((a, b) for index in members for a, b in spans(rows[index]))
    return all(b <= c for (_, b), (c, _) in pairwise(intervals))


def from_labels(rows, owners, labels):
    """Lift per-observation labels to editable tracks, abstaining on conflicting evidence."""
    votes = defaultdict(set)
    for owner, label in zip(owners, labels, strict=True):
        if label >= 0:
            votes[owner].add(int(label))
    clusters = defaultdict(list)
    for owner, choices in votes.items():
        if len(choices) == 1:
            clusters[next(iter(choices))].append(owner)
    groups = []
    trusted = set()
    for members in clusters.values():
        if len(members) < 2 or not disjoint(rows, members):
            continue
        members.sort(key=lambda i: (spans(rows[i])[0][0], i))
        for start in range(0, len(members), 1000):
            part = members[start : start + 1000]
            if len(part) > 1:
                groups.append(part)
                trusted.update(part)
    groups.sort(key=lambda g: (-len(g), spans(rows[g[0]])[0][0], g[0]))
    return groups, trusted
