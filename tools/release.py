"""Package the committed source, lock inventories and receipts. No deployment action."""

import argparse
import hashlib
import io
import json
import subprocess
import tomllib
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT_FILES = {
    ".dockerignore",
    ".env.example",
    ".gitattributes",
    ".github/workflows/ci.yml",
    ".gitignore",
    ".python-version",
    "AGENTS.md",
    "BUILD.md",
    "README.md",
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


def state(phases):
    if set(phases) != {f"P{i:02}" for i in range(40)} or any(
        row.get("state") != "verified"
        or row.get("blocked_by") != []
        or not row.get("checks")
        or any(c.get("exit") != 0 for c in row["checks"])
        for row in phases.values()
    ):
        return "candidate"
    return "ready_for_review"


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
            files[info.filename] = source.read(info)
    return files


def image_ids():
    result = {}
    for service in ("api", "web", "worker"):
        tag = f"indexer-candidate-{service}:local"
        result[tag] = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True
        ).strip()
    return result


def package(out: Path):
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
        "status": state(phases),
        "local_image_ids": image_ids(),
        "alembic_revision": "018",
        "processors": ["srt-1"],
        "model_weights": [],
        "optional_model_sources": json.loads(files["profiles/weights.json"]),
        "profile": "fixture",
        "validated_languages": [],
        "input": "14 second synthetic silent 320x180 MP4 at 25 fps and exact SRT sidecar",
        "capacity": "Single fixture only. Production throughput and storage unmeasured.",
        "privacy": "Reviewed nonpersonal fixture only. No personal inference or export.",
        "reports": "docs/receipts",
        "risks": "docs/limitations.md",
        "next": progress["next"],
        "open": {k: v["blocked_by"] for k, v in phases.items() if v["state"] != "verified"},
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
            zipped.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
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
    package(parser.parse_args().out)
