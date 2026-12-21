"""Compare grouping on a fixed set of generated portraits, never on library footage.

The optional dataset is synthetic-identity-faces by willalexm (CC BY 4.0).
See docs/models.md for the revision, labels, retrieval and evaluation limitations.
"""

import argparse
import hashlib
import random
import re
import tempfile
import time
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from tools.local_tracks import faces as detect
from tools.track_compare import edge_model, faces, group_observations


def build(path, files):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 5, (640, 640))
    if not writer.isOpened():
        raise RuntimeError("FFV1 unavailable")
    try:
        for file in files:
            image = cv2.imread(str(file))
            h, w = image.shape[:2]
            scale = 640 / max(w, h)
            crop = cv2.resize(
                image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
            h, w = crop.shape[:2]
            frame = np.full((640, 640, 3), 128, np.uint8)
            frame[(640 - h) // 2 : (640 - h) // 2 + h, (640 - w) // 2 : (640 - w) // 2 + w] = crop
            writer.write(frame)
    finally:
        writer.release()


def reference_files(directory):
    files = sorted(
        f
        for f in directory.glob("*.jpg")
        if re.fullmatch(r"(?:b_)?id[0-9]+_(?:base|v[0-9]{2})", f.stem)
    )
    if len(files) != 400:
        raise ValueError("Expected the 400 synthetic images described in docs/models.md")
    # Bind each generated portrait to its machine label before decoding.
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
    if digest.hexdigest() != "fd4291693da418287328e99c389413de4a0c186beb2fabb1090d278f862695a7":
        raise ValueError("Unexpected test split or sample bytes")
    return files


def run(directory, *, lighting=False):
    files = reference_files(directory)
    repeated = set(files[:27])
    random.Random(42).shuffle(files)
    if lighting:
        from tools.check_face_lighting import run as lighting_check

        return lighting_check(files)
    labels = [file.stem.rsplit("_", 1)[0] for file in files]
    possible = sum(labels[a] == labels[b] for a, b in combinations(range(len(labels)), 2))
    print(len(set(labels)), "synthetic identities,", possible, "same-identity pairs", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "portraits.avi"
        build(path, files)
        data = detect(str(path), 0, len(files) * 200)
        rows = [
            {"start_ms": at, "end_ms": at + 100, "box": {"xyxy": boxes[0][0]}}
            for at, *_, boxes in data
            if len(boxes) == 1
        ]
        print("Single detections", len(rows), "of", len(files), flush=True)
        if not rows:
            raise ValueError("No detections")
        start = time.monotonic()
        measurements, _ = faces(str(path), rows, density=True)
        if edge_model() is None:
            raise ValueError("Install EdgeFace Base first")
        print("Both encoders in", round(time.monotonic() - start, 2), "seconds", flush=True)
        for use_edge in (False, True):
            start = time.monotonic()
            result = group_observations(
                rows, list(range(len(rows))), measurements, use_edge=use_edge
            )
            groups = result["groups"]
            idx = sorted(
                (i for i, row in enumerate(rows) if files[row["start_ms"] // 200] in repeated),
                key=lambda i: files[rows[i]["start_ms"] // 200],
            )
            subset = group_observations(
                [rows[i] for i in idx],
                list(range(len(idx))),
                [measurements[i] for i in idx],
                use_edge=use_edge,
            )
            print(
                result["model"],
                "first 27",
                len(idx),
                "measured, groups",
                [len(g) for g in subset["groups"]],
                flush=True,
            )
            pairs = [
                (rows[i]["start_ms"] // 200, rows[j]["start_ms"] // 200)
                for group in groups
                for i, j in combinations(group, 2)
            ]
            correct = sum(labels[a] == labels[b] for a, b in pairs)
            name = result["model"]
            print(
                name,
                "usable",
                result["compared"],
                "groups",
                len(groups),
                "correct pairs",
                correct,
                "of",
                possible,
                "wrong pairs",
                len(pairs) - correct,
                "clustering seconds including 27-view check",
                round(time.monotonic() - start, 2),
                flush=True,
            )
            if use_edge and (
                len(pairs) != correct
                or correct < 5131
                or result["compared"] != len(files)
                or max(map(len, subset["groups"]), default=0) != len(repeated)
            ):
                raise ValueError("Face grouping regressed on the pinned synthetic reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lighting", action="store_true")
    args = parser.parse_args()
    run(args.directory, lighting=args.lighting)
