"""Install and switch local models. Run from the checkout root with the API and worker stopped."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import set_key

from indexer.providers import mask, model_files
from tools import clip_models, local_rag, track_models, weights

CORE = ("speech", "image", "text_index", "reranker")
GROUPS = {
    "core": CORE,
    "tracking": ("object", "sound", "comparison", "edgeface", "voice", "wespeaker"),
    "clips": ("clip-gemma", "clip-qwen", "clip-rerank"),
}
GROUPS["all"] = (*CORE, *GROUPS["tracking"], *GROUPS["clips"], "rag", "mask")


@dataclass(frozen=True)
class Bundle:
    root: Path
    files: dict
    download: Callable | None = None


def catalog(defaults=False):
    bundles = {}
    core = json.loads(weights.LOCK.read_bytes()) if defaults else model_files.manifest()
    for name, model in core.items():
        bundles[name] = Bundle(
            model_files.directory(name, model),
            model["files"],
            None if model["revision"].startswith("local-") else partial(weights.download, name),
        )
    for name, model in clip_models.MODELS.items():
        bundles["clip-" + name] = Bundle(
            clip_models.root(name), model["files"], partial(clip_models.verify, name, True)
        )
    for kind, files in track_models.WEIGHTS.items():
        bundles[kind] = Bundle(
            track_models.BASE,
            {name: {"oid": track_models.FILES[name][0]} for name in files},
            partial(track_models.install, files),
        )
    bundles["rag"] = Bundle(
        local_rag.ROOT,
        {name: {"oid": oid} for name, oid in local_rag.MANIFEST["files"].items()},
        partial(local_rag.verify, True),
    )
    bundles["mask"] = Bundle(
        mask.ROOT, {name: {"oid": oid} for name, oid in mask.CHECKSUMS.items()}, mask.install
    )
    return bundles


def selected(names, defaults=False):
    models = catalog(defaults)
    keys = dict.fromkeys(key for name in names for key in GROUPS.get(name, (name,)))
    if "buffalo_l" in keys:
        # An authorized local copy is required. Never include it in bulk downloads.
        from tools import query_faces

        models["buffalo_l"] = Bundle(
            query_faces.ROOT, {k: {"oid": v} for k, v in query_faces.CHECKSUMS.items()}
        )
    for key in keys:
        if key not in models:
            raise ValueError(f"Unknown model {key}. Run plan all to see available models.")
    return {k: models[k] for k in keys}


def destination(bundle, name):
    path = bundle.root / name
    if not path.resolve().is_relative_to(bundle.root.resolve()):
        raise ValueError(f"Unsafe model destination for {name}")
    return path


def missing(bundle):
    absent = []
    for name, spec in bundle.files.items():
        path = destination(bundle, name)
        if not path.exists():
            absent.append(name)
        elif not weights.verify(path, spec):
            raise ValueError(f"Existing file differs. Preserved {path}")
    return absent


def copy_verified(source, target, spec):
    if not source.is_file():
        raise ValueError(f"Missing source file {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        temp = Path(stage) / "asset"
        shutil.copyfile(source, temp)
        if not weights.verify(temp, spec):
            raise ValueError(f"File failed verification: {source}")
        if target.exists():
            raise ValueError(f"Destination already exists: {target}")
        temp.replace(target)


def import_folder(source, key, bundle):
    if bundle.root.is_relative_to(weights.ROOT):
        mirror = source / bundle.root.relative_to(weights.ROOT)
        if mirror.is_dir():
            return mirror
    return source / key if (source / key).is_dir() else source


def process(action, bundles, source=None):
    errors = []
    for key, bundle in bundles.items():
        if action == "plan":
            size = sum(item.get("size", 0) for item in bundle.files.values())
            count = len(bundle.files)
            amount = f"{size / 1e6:,.1f} MB" if size else f"{count} file{'s' if count != 1 else ''}"
            print(f"{key:14} {amount:>12}  {bundle.root}")
            continue
        try:
            if key != "buffalo_l" and not bundle.root.resolve().is_relative_to(
                weights.ROOT.resolve()
            ):
                raise ValueError(f"Unsafe model directory {bundle.root}")
            absent = missing(bundle)
            if absent and action == "install":
                print(f"Installing {key} in {bundle.root}", flush=True)
                if source is not None:
                    folder = import_folder(source, key, bundle)
                    for name in absent:
                        copy_verified(folder / name, destination(bundle, name), bundle.files[name])
                elif bundle.download:
                    bundle.download()
                else:
                    raise ValueError("Reimport the approved local copy with --from-dir")
            elif absent:
                raise ValueError(f"Missing {bundle.root / absent[0]}")
            print(f"Verified {key} in {bundle.root}", flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"{key}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))


def runtime(keys):
    if os.name != "nt" or not set(keys) <= set(CORE):
        raise ValueError("--with-runtime supports the Windows core models. See docs/models.md.")
    for name in sorted({"inference" if k == "speech" else "encoders" for k in keys}):
        folder = Path(".local", name)
        python = folder / "Scripts/python.exe"
        if not folder.exists():
            subprocess.run(["uv", "venv", "--python", "3.12", folder], check=True)
        if not python.is_file() or not (folder / "pyvenv.cfg").is_file():
            raise ValueError(f"Expected an isolated Python environment at {folder}")
        subprocess.run(
            ["uv", "pip", "install", "--python", python, "-r", f"profiles/{name}.lock"],
            check=True,
        )


def swap_checkpoint(key, value, license_ref):
    defaults = json.loads(weights.LOCK.read_bytes())[key]
    choices = model_files.overrides()
    if value == "default":
        bundle = Bundle(model_files.directory(key, defaults), defaults["files"])
        process("check", {key: bundle})
        choices.pop(key, None)
    else:
        if not license_ref or not license_ref.strip():
            raise ValueError("Supply --license-ref for your approved local checkpoint")
        source = Path(value)
        files = {}
        for name in defaults["files"]:
            path = source / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or empty model file {name}")
            with path.open("rb") as data:
                files[name] = {
                    "size": path.stat().st_size,
                    "oid": hashlib.file_digest(data, "sha256").hexdigest(),
                }
        item = {"files": files, "revision": model_files.revision(files), "license": license_ref}
        bundle = Bundle(model_files.directory(key, item), files)
        process("install", {key: bundle}, source)
        choices[key] = item
    # Only switch after the complete replacement has been verified.
    target = model_files.OVERRIDES
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        temp = Path(stage) / "selection.json"
        temp.write_text(json.dumps(choices, indent=2) + "\n", encoding="utf-8")
        temp.replace(target)


SWITCHES = {
    "clip": (
        "CLIP_MODEL",
        {
            "gemma": ("image", "clip-gemma", "clip-rerank"),
            "qwen": ("image", "clip-qwen", "clip-rerank"),
            "off": (),
        },
    ),
    "voice": (
        "VOICE_GROUPING",
        {
            "auto": (),
            "wespeaker": ("wespeaker",),
            "eres2net": ("voice",),
            "hybrid": ("voice", "wespeaker"),
        },
    ),
    "face": (
        "FACE_GROUPING",
        {
            "main": ("comparison",),
            "hybrid": ("comparison", "edgeface"),
            "query-decompose": ("comparison", "edgeface", "buffalo_l"),
        },
    ),
}


def swap(key, value, license_ref):
    if key in CORE:
        swap_checkpoint(key, value, license_ref)
    else:
        setting, choices = SWITCHES[key]
        if value not in choices:
            raise ValueError(f"Choose {key} from {', '.join(choices)}")
        if not Path(".env").is_file() or Path(".env").is_symlink():
            raise ValueError("Run uv run python -m tools.dev init first")
        process("check", selected(choices[value]))
        set_key(".env", setting, value, quote_mode="never")
        print(f"Updated {setting}={value} in .env")
        if setting in os.environ:
            print(f"An exported {setting} takes precedence over .env.")
    print("Restart the API and worker. Reindex recordings after changing encoders.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        prog="uv run python -m tools.setup_models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples
  %(prog)s plan all
  %(prog)s install --with-runtime
  %(prog)s install core --from-dir E:/models
  %(prog)s install clip-qwen clip-rerank
  %(prog)s swap clip qwen
  %(prog)s swap speech E:/my-whisper --license-ref local-review-42
  %(prog)s swap speech default

Review model terms before installation. See docs/models.md for requirements.""",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("plan", "Show the model folders without writing files"),
        ("install", "Download pinned weights or import an offline copy"),
        ("check", "Verify the selected weights offline"),
        ("compact", "Losslessly compress eligible verified weights on Windows NTFS"),
        ("expand", "Undo Windows executable compression on the selected weights"),
    ):
        command = commands.add_parser(action, help=help_text)
        command.add_argument(
            "models",
            nargs="*",
            default=["core"],
            help="core (default), tracking, clips, rag, mask, all or individual names",
        )
        if action == "install":
            command.add_argument(
                "--defaults", action="store_true", help="Stage original weights for rollback"
            )
            options = command.add_mutually_exclusive_group()
            options.add_argument(
                "--from-dir", type=Path, help="Import offline from an existing model folder"
            )
            options.add_argument(
                "--with-runtime",
                action="store_true",
                help="Install the Windows core Python environments too",
            )
    change = commands.add_parser(
        "swap",
        help="Select a verified model or restore the default",
        description="Choose a core checkpoint folder or 'default'. For other settings choose "
        + ", ".join(f"{k} ({', '.join(values)})" for k, (_, values) in SWITCHES.items()),
    )
    change.add_argument("model", choices=(*CORE, *SWITCHES))
    change.add_argument("value", help="Checkpoint folder, default, clip model or grouping mode")
    change.add_argument("--license-ref", help="Approval reference for local weights")
    args = parser.parse_args(argv)
    if args.action == "swap":
        swap(args.model, args.value, args.license_ref)
        return
    bundles = selected(args.models, getattr(args, "defaults", False))
    if args.action in ("compact", "expand"):
        from tools import model_storage

        process("check", bundles)
        files = (
            (destination(bundle, name), spec)
            for bundle in bundles.values()
            for name, spec in bundle.files.items()
        )
        model_storage.resize(files, expand=args.action == "expand")
        return
    if args.action == "install" and args.with_runtime:
        runtime(bundles)
    process(args.action, bundles, getattr(args, "from_dir", None))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
