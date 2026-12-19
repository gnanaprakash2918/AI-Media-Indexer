"""Explicit fetch of pinned public artifacts. No model code, auto-discovery or tokens."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

LOCK = Path("profiles/weights.json")
ROOT = Path(".local/models")


def verify(path: Path, entry: dict):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as data:
        if len(entry["oid"]) == 64:
            digest = hashlib.file_digest(data, "sha256")
        else:
            digest = hashlib.sha1(f"blob {entry['size']}\0".encode(), usedforsecurity=False)
            while chunk := data.read(2**20):
                digest.update(chunk)
    return digest.hexdigest() == entry["oid"]


def directory(channel, root=ROOT):
    spec = json.loads(LOCK.read_bytes())[channel]
    return root / channel / spec["revision"]


def check(channel, root=ROOT):
    spec = json.loads(LOCK.read_bytes())[channel]
    base = directory(channel, root)
    for key, entry in spec["files"].items():
        target = base / key
        if not target.resolve().is_relative_to(root.resolve()) or not verify(target, entry):
            raise ValueError(f"Missing or changed {channel} artifact {key}")
    return base


def fetch(url: str, part: Path, size: int):
    import httpx

    for attempt in range(5):
        offset = part.stat().st_size if part.exists() else 0
        if offset == size:
            return
        if offset > size:
            raise ValueError("Oversized partial file")
        try:
            with httpx.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=75,
                headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"},
            ) as response:
                if response.status_code not in (200, 206):
                    print("Download HTTP status", response.status_code, flush=True)
                    raise OSError("Download refused")
                if response.status_code == 206:
                    if response.headers.get("content-range") != f"bytes {offset}-{size - 1}/{size}":
                        raise ValueError("Unexpected content range")
                else:
                    offset = 0
                with part.open("ab" if offset else "wb") as stream:
                    for data in response.iter_bytes(1024**2):
                        if stream.tell() + len(data) > size:
                            raise ValueError("Unbounded response")
                        stream.write(data)
            if part.stat().st_size == size:
                return
        except (httpx.HTTPError, OSError):
            pass
        time.sleep(2**attempt)
    raise RuntimeError("Incomplete download. Re-run to resume.")


def download(channel, cache=None):
    spec = json.loads(LOCK.read_bytes())[channel]
    base = directory(channel)
    for name, entry in spec["files"].items():
        target = base / name
        if not target.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Invalid destination")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not verify(target, entry):
                raise ValueError(f"Existing file differs: {name}")
            continue
        part = target.with_suffix(target.suffix + ".part")
        if cache and verify(cache / name, entry):
            print("Verified local copy", name, flush=True)
            shutil.copyfile(cache / name, part)
        else:
            print("Fetching", channel, name, entry["size"], flush=True)
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
            fetch(url, part, entry["size"])
        if not verify(part, entry):
            raise ValueError("Artifact mismatch: " + name)
        part.rename(target)
    return check(channel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "check"])
    parser.add_argument("channel", choices=[*json.loads(LOCK.read_bytes()), "all"])
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    for key in json.loads(LOCK.read_bytes()) if args.channel == "all" else [args.channel]:
        if args.action == "fetch":
            download(key, args.cache)
        else:
            check(key)
        print("Verified", key, flush=True)
