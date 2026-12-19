"""Install only pre-approved, locally supplied model artifacts."""

import argparse
import os
import shutil
from pathlib import Path

import yaml

from indexer.db.session import settings
from indexer.providers.registry import Manifest


def check(profile):
    config = yaml.safe_load(Path("profiles", profile + ".yaml").read_text())
    for channel in config["required_if_present"]:
        if channel in ("text_index", "subtitles"):
            continue
        manifest = settings.model_root / (channel + ".json")
        if not manifest.is_file():
            raise SystemExit("Missing approved manifest for " + channel)
        Manifest.model_validate_json(manifest.read_bytes()).check(settings.model_root)
    print("Required artifacts present for", profile)


def install(manifest):
    entry = Manifest.model_validate_json(manifest.read_bytes())
    if entry.license_ref != os.getenv("APPROVED_LICENSE") or entry.artifact_digest != os.getenv(
        "APPROVED_DIGEST"
    ):
        raise SystemExit("Missing deployment approval")
    source = entry.check(manifest.parent)
    target = (settings.model_root / entry.repo_or_local_id).resolve()
    if not target.is_relative_to(settings.model_root.resolve()):
        raise ValueError
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as data, target.open("xb") as output:
        shutil.copyfileobj(data, output)
    entry.check(settings.model_root)
    with (settings.model_root / manifest.name).open("x") as out:
        out.write(entry.model_dump_json())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    commands.add_parser("check").add_argument(
        "--profile", required=True, choices=["fixture", "base", "plus", "live"]
    )
    commands.add_parser("install").add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "check":
        check(args.profile)
    elif args.action == "install":
        install(args.manifest)
    else:
        for path in sorted(settings.model_root.glob("*.json")):
            entry = Manifest.model_validate_json(path.read_bytes())
            print(entry.provider, entry.immutable_revision)
