"""Stress face grouping with synthetic side lighting, color casts and small crops.

Use the pinned generated test split from docs/models.md. Detect and align before
degrading the crop to isolate recognition from detection. No descriptors are saved.
"""

import random
from itertools import combinations

import cv2
import numpy as np

from tools import edgeface, main_faces
from tools.track_compare import edge_model, face_models, group_observations


def vary(crop, index):
    side = (index % 2) * 2 - 1
    dark = (0.14, 0.23, 0.34, 0.70, 0.95)[index % 5]
    gain = dark + (1 - dark) / (1 + np.exp(-side * (np.arange(112) - 53) / 9))
    tint = ((0.55, 0.84, 1.1), (1, 0.78, 0.56), (0.95, 1, 0.88), (0.7, 0.76, 0.86))[index % 4]
    size = (20, 24, 28, 36, 44)[(index // 5) % 5]
    small = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    enlarged = cv2.resize(small, (112, 112))
    return np.clip(enlarged * gain[None, :, None] * tint, 0, 255).astype(np.uint8)


def measure(templates, labels, pose, pairs):
    rows = [{"spans": [(i * 1000, i * 1000 + 900)]} for i in range(len(templates))]
    report = group_observations(
        rows,
        [i for i, track in enumerate(templates) for _ in track],
        [pairs[j] for track in templates for j in track],
        use_edge=True,
    )
    predicted = list(range(len(templates)))
    for group in report["groups"]:
        for member in group:
            predicted[member] = group[0]
    correct = total = wrong = across = recovered = 0
    for i, j in combinations(range(len(templates)), 2):
        a, b = templates[i][0], templates[j][0]
        same = labels[a] == labels[b]
        joined = predicted[i] == predicted[j]
        changed = same and (pose[a] > 0.18) != (pose[b] > 0.18)
        total += same
        correct += same and joined
        wrong += not same and joined
        across += changed
        recovered += changed and joined
    print(
        len(templates),
        "tracks",
        len(report["usable"]),
        "usable",
        len(report["groups"]),
        "groups",
        "correct pairs",
        correct,
        "of",
        total,
        "wrong pairs",
        wrong,
        "across pose bins",
        recovered,
        "of",
        across,
        flush=True,
    )
    return correct, wrong, recovered


def run(files):
    detector, encoder = face_models()
    model = edge_model()
    if model is None:
        raise ValueError("Install EdgeFace Base first")
    crops, labels, pose = [], [], []
    for index, file in enumerate(files):
        image = cv2.imread(str(file))
        detector.setInputSize(image.shape[1::-1])
        _, found = detector.detect(image)
        if found is None or len(found) != 1:
            continue
        face = found[0]
        # Horizontal nose offset in eye-distance units is only a proxy for head turn.
        offset = abs((face[8] - 0.5 * (face[4] + face[6])) / max(1, face[6] - face[4]))
        pose.append(float(offset))
        crops.append(vary(encoder.alignCrop(image, face), index))
        labels.append(file.stem.rsplit("_", 1)[0])
    print(len(crops), "aligned of", len(files), flush=True)
    pairs = []
    for start in range(0, len(crops), edgeface.BATCH):
        batch = crops[start : start + edgeface.BATCH]
        pairs.extend(
            zip(
                [main_faces.encode(encoder, c) for c in batch],
                model.embed_views(batch),
                strict=True,
            )
        )
    single = measure([[i] for i in range(len(pairs))], labels, pose, pairs)
    # Machine labels create simulated three-view tracks only. No labels
    # enter the grouping function or decide between competing tracks.
    tracks = []
    for label in sorted(set(labels)):
        ids = [i for i, value in enumerate(labels) if value == label]
        ids = sorted(ids, key=pose.__getitem__)
        tracks.extend(ids[start : start + 3] for start in range(0, len(ids) - 2, 3))
    random.Random(997).shuffle(tracks)
    multiple = measure(tracks, labels, pose, pairs)
    # Baseline on the pinned test split at 30db9ac. The original generated
    # portraits are reused, so these are regression checks, not an accuracy claim.
    if len(crops) < 399 or single[1] or multiple[1]:
        raise ValueError("Missing evidence or cross-person matches in lighting check")
    if single[0] < 3534 or multiple[0] < 291 or single[2] < 1456 or multiple[2] < 104:
        raise ValueError("Fewer correct pairs than the baseline in the lighting check")
