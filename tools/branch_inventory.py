"""Inventory repository branches without importing or running code from them."""

import argparse
import ast
import csv
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from tools.branch_decisions import decision

SNAPSHOT = Path("docs/branch-heads.json")
INVENTORY = Path("docs/branch-features.csv")
SOURCE = {
    ".py",
    ".ts",
    ".tsx",
    ".jsx",
    ".js",
    ".mjs",
    ".html",
    ".ps1",
    ".sh",
    ".sql",
    ".cjs",
    ".css",
    ".toml",
    ".yaml",
    ".yml",
    ".Dockerfile",
    ".cuda",
    ".cpu",
    ".mako",
    ".conf",
    ".ini",
}
ROUTES = Path("docs/branch-routes.csv")


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8")


def branches():
    rows = git(
        "for-each-ref",
        "--format=%(refname:short) %(objectname) %(symref)",
        "refs/heads",
        "refs/remotes",
    )
    return {
        line.split()[0]: line.split()[1] for line in rows.splitlines() if len(line.split()) == 2
    }


def python_features(code):
    routes, symbols, flags = set(), set(), set()
    try:
        nodes = ast.walk(ast.parse(code))
    except SyntaxError:
        # The checkout can use newer grammar than the local interpreter.
        return set(), set(re.findall(r"(?m)^\s*(?:async )?(?:def|class) (\w+)", code)), set()
    for obj in nodes:
        if isinstance(obj, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not obj.name.startswith("_"):
                symbols.add(obj.name)
            for decorator in obj.decorator_list:
                if not isinstance(decorator, ast.Call) or not isinstance(
                    decorator.func, ast.Attribute
                ):
                    continue
                verb = decorator.func.attr
                if (
                    verb not in ("get", "post", "put", "patch", "delete", "websocket", "route")
                    or not decorator.args
                ):
                    continue
                path = decorator.args[0]
                if isinstance(path, ast.Constant) and isinstance(path.value, str):
                    routes.add(f"{verb.upper()} {path.value or '(router root)'}")
        if (
            isinstance(obj, ast.Call)
            and isinstance(obj.func, ast.Attribute)
            and obj.func.attr in ("add_argument", "option")
        ):
            for arg in obj.args:
                if isinstance(arg, ast.Constant) and str(arg.value).startswith("--"):
                    flags.add(str(arg.value))
    return routes, symbols, flags


def scan(heads):
    files: dict[tuple[str, str], list[str]] = defaultdict(list)
    for ref, sha in heads.items():
        if not re.fullmatch("[0-9a-f]{40}", sha):
            raise ValueError("Expected a full commit ID")
        for record in git("ls-tree", "-rz", sha).split("\0"):
            if not record:
                continue
            header, path = record.split("\t", 1)
            _, kind, blob = header.split()
            if kind != "blob" or path.startswith((".agents/", ".idea/", "node_modules/")):
                continue
            if Path(path).suffix in SOURCE or Path(path).name in (
                "Dockerfile",
                "Makefile",
                "package.json",
            ):
                files[path, blob].append(ref)
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as batch:
        assert batch.stdin and batch.stdout
        for (path, blob), refs in sorted(files.items()):
            batch.stdin.write((blob + "\n").encode())
            batch.stdin.flush()
            length = int(batch.stdout.readline().split()[2])
            raw = batch.stdout.read(length)
            if len(raw) != length or batch.stdout.read(1) != b"\n":
                raise ValueError("Truncated git object")
            code = raw.decode("utf-8-sig", errors="replace")
            if path.endswith(".py"):
                routes, symbols, flags = python_features(code)
            elif path.endswith(".css"):
                routes, symbols, flags = (
                    set(),
                    set(re.findall(r"\.([a-zA-Z][\w-]*)\s*[{,:]", code)),
                    set(),
                )
            else:
                routes = set(re.findall(r'<Route\s+path="([^"]+)"', code))
                symbols = set(
                    re.findall(
                        r"(?m)^(?:export (?:default )?)?(?:async )?(?:function|class|interface|type|const) (\w+)",
                        code,
                    )
                )
                flags = set()
            yield [
                path,
                blob,
                " | ".join(refs),
                *(" | ".join(sorted(f)) for f in (routes, symbols, flags)),
            ]
        batch.stdin.close()
        if batch.wait():
            raise RuntimeError("Git batch failed")


def safe(cell):
    # Commands such as --resume must remain literal when opening this as a spreadsheet.
    return "'" + cell if cell.startswith(("-", "+", "=", "@")) else cell


def summarize(rows):
    entries: dict[str, tuple[set[str], set[str]]] = defaultdict(lambda: (set(), set()))
    for path, _, refs, routes, *_ in rows:
        # Test-only handlers remain in the source inventory but are never product endpoints.
        if not routes or "tests" in Path(path).parts or Path(path).name.startswith("test_"):
            continue
        for route in routes.split(" | "):
            if Path(path).name == "councils.py":
                verb, _, suffix = route.partition(" ")
                route = f"{verb} /councils{suffix.replace('(router root)', '')}"
            elif route.endswith("(router root)") and path == "src/indexer/api/routes/session.py":
                route = route.replace("(router root)", "/libraries/{library_id}")
            elif route.endswith("(router root)"):
                route += f" [{Path(path).stem}]"
            entries[route][0].update(refs.split(" | "))
            entries[route][1].add(path)
    with ROUTES.open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["route", "family", "review", "workflow or gap", "branches", "source files"]
        )
        for route, (refs, files) in sorted(entries.items()):
            family = family_for(route)
            review, note = decision(route, family, "origin/main" in refs, "complete-revamp" in refs)
            writer.writerow(
                [
                    safe(route),
                    family,
                    review,
                    note,
                    " | ".join(sorted(refs)),
                    " | ".join(sorted(files)),
                ]
            )
    print(f"{len(entries)} distinct route signatures")


def family_for(route):
    for family, pattern in (
        ("Identity", "/faces|/voices|/identit|/clusters|/entities|/speakers|link-speaker"),
        ("Governance", "/auth|/privacy|/permissions|/session|/withdrawals|audit-logs"),
        ("Monitoring", "/cctv|/prune$"),
        ("Automation", "/agent|/a2a|/mcp|/ask"),
        ("Providers", "council|council_name|/encode|/grounding"),
        (
            "Editing",
            "/regions|/redact|/export|inpaint|/events.*(merge|split)|transcripts|corrections",
        ),
        ("Tracking", "mask|/tracks|/tracking|/people|overlay|/tag-object"),
        ("Relevance", "feedback|eval-queries"),
        ("Links", "graph|/social|/sequence"),
        ("Retrieval", "/search|/similar|/saved-search"),
        (
            "Operations",
            "health|/ready|/config|/settings|/system|/stats|/capabilities|/metrics|/mode|/prune",
        ),
        ("Jobs", "/jobs|/pause|/resume|/cancel"),
        ("Import", r"ingest|intake|upload|/scan|transcribe|/import|reindex|\[ingest\]"),
        ("Player", r"/media|/video|video_id|/player|/timeline|/events|\[events\]"),
        ("Workspace", r"/l/|/librar|^(?:GET )?/\Z|^\*\Z"),
    ):
        if re.search(pattern, route):
            return family
    return "Inspect"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Replace the pinned baseline with current local and remote-tracking refs",
    )
    args = parser.parse_args()
    if args.refresh:
        SNAPSHOT.write_text(
            json.dumps(branches(), sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    heads = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    rows = list(scan(heads))
    with INVENTORY.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["file", "blob", "branches", "routes", "symbols", "options"])
        writer.writerows([safe(cell) for cell in row] for row in rows)
    summarize(rows)
    print(f"{len(heads)} refs, {len(set(heads.values()))} heads, {len(rows)} file versions")


if __name__ == "__main__":
    main()
