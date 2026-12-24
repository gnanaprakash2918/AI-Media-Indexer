"""Compare query-decompose and combined grouping on identical aligned synthetic images."""

import argparse
import random
from itertools import combinations
from pathlib import Path

import cv2

from tools import main_faces
from tools import query_faces as q
from tools.check_face_benchmark import build, reference_files
from tools.check_face_lighting import vary
from tools.track_compare import edge_model, face_models, group_observations


def check_video(files):
    import tempfile

    from tools.local_tracks import faces

    # Four identities, three samples each. Exercise video time, detection and both grouping paths.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.avi"
        by_label = {}
        for f in files:
            by_label.setdefault(f.stem.rsplit("_", 1)[0], []).append(f)
        clips = [group[j] for j in range(3) for group in list(by_label.values())[:4]]
        labels = [f.stem.rsplit("_", 1)[0] for f in clips]
        if len(set(labels)) != 4:
            raise ValueError("Invalid labels")
        build(path, clips)
        data = faces(str(path), 0, len(clips) * 200, query_face=True)
        if len(data) != len(clips) or any(len(boxes) != 1 for *_, boxes in data):
            raise ValueError("Missing or ambiguous SCRFD video detections")
        rows = [
            {"start_ms": at, "end_ms": stop, "box": {"xyxy": boxes[0][0]}}
            for at, stop, *_, boxes in data
        ]
        expected = {frozenset(i for i, label in enumerate(labels) if label == k) for k in labels}
        for ingest in (True, False):
            report = q.compare(str(path), rows, "automatic", ingest=ingest)
            measured = {frozenset(group) for group in report["groups"]}
            print(
                "Video",
                report["model"],
                len(measured),
                "groups",
                report["compared"],
                "compared",
                flush=True,
            )
            if measured != expected:
                raise ValueError("Video membership error")


def run(directory):
    files = reference_files(directory)
    check_video(files)
    random.Random(42).shuffle(files)
    labels = []
    views = []
    shadow = []
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        found = q.detect(img)
        if len(found) != 1:
            continue
        t = q.transform(found[0][4:14].reshape(5, 2))
        if t is None:
            continue
        crop = cv2.warpAffine(img, t, (112, 112))
        views.append(crop)
        shadow.append(vary(crop, i))
        labels.append(f.stem.rsplit("_", 1)[0])
    print("ArcFace aligned", len(views), len(set(labels)), flush=True)
    if len(views) != 400:
        raise ValueError("Missing portraits")
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(len(labels))]
    owners = list(range(len(rows)))
    expected = sum(labels[i] == labels[j] for i, j in combinations(owners, 2))
    _, encoder = face_models()
    model = edge_model()
    failed = False
    for name, images in [("plain", views), ("lighting", shadow)]:
        observations = []
        for start in range(0, len(views), q.BATCH):
            batch = images[start : start + q.BATCH]
            observations.extend(
                zip(
                    q.embed(batch),
                    [main_faces.encode(encoder, c) for c in batch],
                    model.embed_views(batch),
                    strict=True,
                )
            )
        arc = [v for v, _, _ in observations]
        base = group_observations(rows, owners, [(s, e) for _, s, e in observations], use_edge=True)

        def score(tag, rep, name=name):
            pairs = [(a, b) for g in rep["groups"] for a, b in combinations(g, 2)]
            correct = sum(labels[i] == labels[j] for i, j in pairs)
            wrong = len(pairs) - correct
            print(
                name,
                tag,
                rep["model"],
                len(rep["groups"]),
                correct,
                "of",
                expected,
                "wrong",
                wrong,
                "singles",
                len(rows) - sum(map(len, rep["groups"])),
                flush=True,
            )
            return correct, wrong

        previous, _ = score("previous", base)
        # Both fresh runs must preserve the prior reviewed regression floor.
        minimum = max(previous, expected if name == "plain" else 4699)
        prior = {}
        for ingest in (True, False):
            score("branch", q.group_vectors(rows, arc, ingest=ingest))
            combined = q.fuse(rows, owners, observations, ingest=ingest)
            correct, wrong = score("combined", combined)
            failed |= bool(wrong or correct < minimum)
            if ingest:
                prior = {i: group[0] for group in combined["groups"] for i in group}
        # Reproduce the API's anonymous prior memberships without giving the
        # matcher identity labels. A second pass must not lose correct pairs.
        existing = [dict(row, prior=prior.get(i, i)) for i, row in enumerate(rows)]
        recovered, wrong = score("regroup", q.fuse(existing, owners, observations))
        failed |= bool(wrong or recovered < correct)
    if failed:
        raise ValueError("Check cross-person matches and lost pairs")


def check_accessories():
    """Run both grouping paths on the generated avatar under changes in appearance."""
    import tempfile

    from tools.check_face_groups import accessory_views, views
    from tools.local_tracks import faces

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "views.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 5, (480, 360))
        images = [*views(), *accessory_views()]
        try:
            for image in images:
                writer.write(image)
        finally:
            writer.release()
        data = faces(path, 0, 200 * len(images), query_face=True)
        rows = [
            {"start_ms": at, "end_ms": stop, "box": {"xyxy": boxes[0][0]}}
            for at, stop, *_, boxes in data
            if len(boxes) == 1
        ]
        print("Accessory views with one detection", len(rows), "of", len(images), flush=True)
        if len(rows) != len(images):
            raise ValueError("Missing or duplicate detections")
        for ingest in (True, False):
            report = q.compare(path, rows, "automatic", ingest=ingest)
            print(report["model"], "group sizes", list(map(len, report["groups"])), flush=True)
            if report["groups"] != [list(range(len(images)))]:
                raise ValueError("Split accessory group")


def verify_installation():
    """Exercise both pinned weights and clustering runtimes without opening any media."""
    import numpy as np

    from tools.track_models import ready

    for kind in ("comparison", "edgeface"):
        if not ready(kind):
            raise ValueError(f"Missing or incorrect {kind} weights")
    q.detect(np.zeros((640, 640, 3), np.uint8))
    patch = np.full((112, 112, 3), 128, np.uint8)
    edge = edge_model()
    if edge is None or q.embed([patch])[0] is None or edge.embed([patch])[0] is None:
        raise ValueError("Invalid face descriptors")
    samples = np.repeat(np.eye(2), 3, axis=0)
    for method in (q.density, q.average):
        labels = method(samples)
        if set(labels[:3]) == set(labels[3:]) or len(set(labels)) != 2 or min(labels) < 0:
            raise ValueError("Clustering runtime check failed")
    for name in (q.DETECTOR, q.RECOGNIZER):
        print(name, q.model(name).session.get_providers()[0])
    print("Face model and clustering checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--accessories", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    verify_installation()
    if args.accessories:
        check_accessories()
    if directory is not None:
        run(directory)
