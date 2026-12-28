"""Package the committed source, lock inventories and receipts. No deployment action."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import tomllib
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from alembic.script import ScriptDirectory

from tools.checkpoint import needs_verification

# A new screenshot at an old path still needs a separate synthetic-data review.
SYNTHETIC_IMAGES = {
    "apps/web/public/studio-card.png": "86be61f53f12ea4aa1853ff7bb081cf2712b00cb0dffc1b1a556aed6deb46edf",
    "apps/web/gpu/avatar.png": "e7966839bef51196b25ca85ffbeff1b0e2194635ba246a3d561183bb5b3e8395",
    "docs/face-clips.png": "8eb830c1e079fc46a5ab19f3ebe41b918ce0774d059b6a25377e024ecb98c9f1",
    "docs/face-follow.png": "c036f69ab877f7b91800cd359912cb909d2b111420cfea96952e5bd12483b032",
    "docs/follow-multiple.png": "76e128a69c2d5a5bb1f4737b2bc1a0ba81e465c37e7d47d6ef30a478e6d20325",
    "docs/motion/studio.gif": "021899caf91187b79e3aba51102474d3c81a05ad8b7d8bf71f9d143dd7646c10",
    "docs/motion/studio.png": "8d338b4912f00995a83b6c5cb7492f325506d361fb3d0047eedefb8a38d4090c",
    "docs/sam-tracking.png": "ba5909a582cfb1a35023c9f823a4432b179dfb9b88d512c07e352cd5d3c1ac3e",
    "docs/silent-frame-search.png": "401454b920ee643a6167d0266d07f1a9da0f35bc4e07283e84c41282127c66e3",
    "docs/voice-clips.png": "1fb813f5842036656033122f0952702f8441318edadc0fb8165ba2494806cc1b",
}

ROOT_FILES = {
    *SYNTHETIC_IMAGES,
    "docs/architecture-guide.pdf",
    "docs/system-map.pdf",
    "docs/architecture.svg",
    "docs/motion/architecture.svg",
    "docs/motion/mark.svg",
    "docs/indexing-benchmark.svg",
    "docs/performance.svg",
    "docs/branch-features.csv",
    "docs/branch-heads.json",
    "docs/branch-routes.csv",
    "docs/receipts/ask-synthetic-v1.json",
    "profiles/gpu.in",
    "profiles/gpu.lock",
    "profiles/ocr.in",
    "profiles/ocr.lock",
    "profiles/rag.json",
    "profiles/clip_models.json",
    ".dockerignore",
    ".env.example",
    ".gitattributes",
    ".github/workflows/ci.yml",
    ".gitignore",
    ".python-version",
    "AGENTS.md",
    "BUILD.md",
    "README.md",
    "RUN.md",
    "SECURITY.md",
    "start.cmd",
    "start.sh",
    "alembic.ini",
    "pyproject.toml",
    "uv.lock",
    "migrations/README",
    "profiles/weights.json",
    "profiles/encoders.lock",
    "profiles/inference.lock",
    "docs/progress.json",
    "apps/web/index.html",
    "apps/web/openapi.json",
    "apps/web/tsconfig.json",
    "apps/web/package.json",
    "apps/web/package-lock.json",
    "apps/web/public/indexer.svg",
    "apps/web/public/platform.svg",
    "tests/gold/plan.json",
    "tests/gold/presentation.json",
    "tests/gold/clocks.json",
}
EXTENSIONS = {
    "src/indexer/": {".py"},
    "src/indexer/providers/prompts/": {".txt"},
    "tests/": {".py"},
    "tools/": {".py"},
    "apps/web/": {".ts", ".tsx", ".css"},
    "docs/": {".md"},
    "eval/": {".py"},
    "infra/": {".yaml", ".Dockerfile", ".conf"},
    "migrations/": {".mako", ".py"},
    "profiles/": {".yaml"},
}


def allowed(name: str):
    path = PurePosixPath(name)
    if name in ROOT_FILES:
        return True
    if (
        "\\" in name
        or path.is_absolute()
        or str(path) != name
        or any(
            p.startswith(".")
            or p in {"dist", "private", "data", "models", "node_modules", "uploads"}
            for p in path.parts
        )
    ):
        return False
    return any(
        name.startswith(prefix) and path.suffix in allowed_ext
        for prefix, allowed_ext in EXTENSIONS.items()
    )


def reviewed(key, row, files):
    from tools.verify import gates

    path = f"docs/receipts/{key}.md"
    if (
        not isinstance(row, dict)
        or needs_verification(row)
        or row.get("receipt") != path
        or path not in files
    ):
        return False
    digest = row.get("revision_or_diff_id")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        return False
    checks = row.get("checks")
    expected = [[Path(cmd[0]).stem, *cmd[1:]] for cmd in gates(key)]
    if not isinstance(checks, list) or not checks or len(checks) != len(expected):
        return False
    for check, command in zip(checks, expected, strict=True):
        if (
            not isinstance(check, dict)
            or check.get("command") != command
            or type(check.get("exit")) is not int
            or check["exit"] != 0
        ):
            return False
    # Read only the last checkpoint. Never fall back to an older passing block
    # when a later review is incomplete, failed or superseded.
    try:
        data = files[path].decode("utf-8").replace("\r\n", "\n")
        _, heading, latest = ("\n" + data).rpartition("\n## ")
        if not heading or not latest.startswith(f"{key} · verified\n"):
            return False
        _, marker, payload = latest.partition("\n```json\n")
        if not marker or not payload.rstrip().endswith("\n```"):
            return False
        log = json.loads(payload.rstrip().removesuffix("\n```"))
    except (UnicodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(log, dict)
        and log.get("passed") is True
        and log.get("open") == []
        and log.get("inputs_sha256") == digest
        and log.get("checks") == checks
    )


def pending_review(phases, files):
    keys = {f"P{i:02}" for i in range(40)}
    return sorted(
        (phases.keys() - keys) | {key for key in keys if not reviewed(key, phases.get(key), files)}
    )


def state(phases, files=None):
    return "candidate" if pending_review(phases, files or {}) else "ready_for_review"


def git(*args):
    return subprocess.check_output(["git", *args])


def snapshot(revision):
    with ZipFile(io.BytesIO(git("archive", "--format=zip", revision))) as source:
        files = {}
        for info in source.infolist():
            if info.is_dir():
                continue
            if not allowed(info.filename) or (info.external_attr >> 28) == 10:
                raise ValueError("Unexpected source entry: " + info.filename)
            data = source.read(info)
            pin = SYNTHETIC_IMAGES.get(info.filename)
            if pin and hashlib.sha256(data).hexdigest() != pin:
                raise ValueError("Unreviewed fixture image: " + info.filename)
            files[info.filename] = data
    return files


def schema_revision(directory: Path) -> str:
    head = ScriptDirectory(str(directory)).get_current_head()
    if not head:
        raise ValueError("Missing migration head")
    return head


def image_ids(image_tag="local"):
    result = {}
    for service in ("api", "web", "worker"):
        tag = f"indexer-candidate-{service}:{image_tag}"
        result[tag] = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True
        ).strip()
    return result


def archive_entry(name: str) -> ZipInfo:
    info = ZipInfo(name)
    if name == "start.sh":
        # Preserve the Linux entry point even when packaging on Windows.
        info.create_system = 3
        info.external_attr = 0o100755 << 16
    return info


def package(out: Path, image_tag="local"):
    if git("status", "--porcelain"):
        raise ValueError("Commit or isolate unfinished work before packaging")
    head = git("rev-parse", "HEAD").decode().strip()
    files = snapshot(head)
    progress = json.loads(files["docs/progress.json"])
    phases = progress["phases"]
    py = tomllib.loads(files["uv.lock"].decode())["package"]
    web = json.loads(files["apps/web/package-lock.json"])["packages"]
    metadata = {
        "revision": head,
        "status": state(phases, files),
        "requires_verification": pending_review(phases, files),
        "local_image_ids": image_ids(image_tag),
        "image_provenance": "Local inventory only. Image builds are not bound to this revision.",
        "alembic_revision": schema_revision(Path("migrations")),
        "processors": ["srt-1"],
        "model_weights": [],
        "optional_model_sources": json.loads(files["profiles/weights.json"]),
        "optional_clip_model_sources": json.loads(files["profiles/clip_models.json"]),
        "profile": "fixture",
        "validated_languages": [],
        "input": "14 second synthetic silent 320x180 MP4 at 25 fps and exact SRT sidecar",
        "capacity": "Single fixture only. Production throughput and storage unmeasured.",
        "privacy": "Reviewed nonpersonal fixture only. No personal inference or export.",
        "reports": "docs/receipts",
        "risks": "docs/limitations.md",
        "next": progress["next"],
        "open": {k: v["blocked_by"] for k, v in phases.items() if needs_verification(v)},
        "python": [[p["name"], p["version"]] for p in py],
        "npm": [[k, p.get("version"), p.get("license")] for k, p in web.items() if k],
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }
    files["MANIFEST.json"] = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"media-indexer-{metadata['status']}-{head[:10]}.zip"
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zipped:
        for name, data in sorted(files.items()):
            zipped.writestr(archive_entry(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(buffer) as zipped:
        assert zipped.testzip() is None and set(zipped.namelist()) == set(files)
        for name, digest in metadata["sha256"].items():
            if hashlib.sha256(zipped.read(name)).hexdigest() != digest:
                raise ValueError("Corrupted archive")
    content = buffer.getvalue()
    if not archive.exists():
        with archive.open("xb") as target:
            target.write(content)
    if archive.read_bytes() != content:
        raise ValueError("Destination has different content")
    print(archive, hashlib.sha256(content).hexdigest(), len(files), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(".local/releases"))
    parser.add_argument("--image-tag", default="local", help="Tag shared by the three local builds")
    args = parser.parse_args()
    package(args.out, args.image_tag)
