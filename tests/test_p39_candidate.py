import ast
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from importlib.util import resolve_name
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import release
from tools.release import allowed, state


@pytest.mark.parametrize(
    "name", ["architecture.md", "production-audit.md", "repository-audit.md", "motion.md"]
)
def test_handoff_is_navigable(name):
    guide = Path("docs") / name
    content = guide.read_text(encoding="utf-8")
    assert allowed(guide.as_posix())
    assert f"({guide.as_posix()})" in Path("README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", content):
        if "://" not in target:
            assert (guide.parent / target).exists(), target


def test_architecture_figures_are_accessible():
    guide = Path("docs/architecture.md")
    content = guide.read_text(encoding="utf-8")
    for name in ("architecture.svg", "indexing-benchmark.svg"):
        path = guide.with_name(name)
        assert f"({name})" in content and allowed(path.as_posix())
        svg = ET.parse(path).getroot()
        assert svg.findtext("{*}title") and svg.findtext("{*}desc")


def test_motion_guide_and_reviewed_previews():
    readme = Path("README.md").read_text(encoding="utf-8")
    guide = Path("docs/motion.md").read_text(encoding="utf-8")
    assert "(motion.md)" in Path("docs/architecture.md").read_text(encoding="utf-8")
    assert "prefers-reduced-motion" in readme
    for asset in ("mark.svg", "architecture.svg"):
        path = Path("docs/motion") / asset
        assert allowed(path.as_posix()) and f"(motion/{asset})" in guide
        root = ET.parse(path).getroot()
        assert root.findtext("{*}title") and root.findtext("{*}desc")
    for asset in ("studio.gif", "studio.png"):
        path = Path("docs/motion") / asset
        assert path.as_posix() in readme
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == release.SYNTHETIC_IMAGES[path.as_posix()]
        )
    assert "docs/motion/studio.mp4" in readme
    assert not allowed("docs/motion/studio.mp4")
    assert not allowed("docs/motion/other.gif")


def test_studio_card_is_reviewed_and_available_to_the_web_build():
    card = Path("apps/web/public/studio-card.png")
    assert allowed(card.as_posix())
    assert (
        hashlib.sha256(card.read_bytes()).hexdigest() == release.SYNTHETIC_IMAGES[card.as_posix()]
    )
    assert not allowed("apps/web/public/other.png")
    rules = Path(".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "!" + card.as_posix() in rules
    build = Path("infra/web.Dockerfile").read_text(encoding="utf-8")
    assert build.index("ARG VITE_PUBLIC_ORIGIN") < build.index("RUN npx vite build")


def test_architecture_documents_the_migration_head():
    head = release.schema_revision(Path("migrations"))
    guide = Path("docs/architecture.md").read_text(encoding="utf-8")
    assert re.search(rf"^\| (?:\d+–)?{re.escape(head)} \|", guide, re.MULTILINE)


def test_shared_modules_do_not_depend_on_the_http_layer():
    root = Path("src/indexer")
    violations = []
    for path in sorted(root.rglob("*.py")):
        if path.is_relative_to(root / "api"):
            continue
        package = ".".join(path.parent.relative_to(root.parent).parts)
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                names = [f"{base}.{item.name}" for item in node.names]
            elif isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            else:
                continue
            if any(name == "indexer.api" or name.startswith("indexer.api.") for name in names):
                violations.append(f"{path}:{node.lineno}")
    assert not violations, violations


def test_architecture_http_inventory():
    paths = json.loads(Path("apps/web/openapi.json").read_bytes())["paths"]
    library = "/api/v1/libraries/{library_id}"
    prefixes = {"Root": "", "Library": library, "Video": library + "/videos/{video_id}"}
    documented = set()
    for row in Path("docs/architecture.md").read_text(encoding="utf-8").splitlines():
        if not row.startswith("| "):
            continue
        scope = row.split("|")[1].strip()
        if scope in prefixes:
            for method, suffix in re.findall(r"`(GET|POST|PUT|PATCH|DELETE) (/[^\s`]+)`", row):
                documented.add((method.lower(), prefixes[scope] + suffix))
    assert documented == {(method, path) for path, methods in paths.items() for method in methods}
    operations = [op for methods in paths.values() for op in methods.values()]
    empty = sum(
        any(
            reply.get("content", {}).get("application/json", {}).get("schema") == {}
            for code, reply in op["responses"].items()
            if code.startswith("2")
        )
        for op in operations
    )
    guide = Path("docs/architecture.md").read_text(encoding="utf-8")
    assert f"{empty} of {len(operations)} operations with an empty JSON success schema" in guide


def test_manifest_tracks_the_migration_head(tmp_path):
    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "first.py").write_text('revision = "first"\ndown_revision = None\n')
    assert release.schema_revision(tmp_path) == "first"
    (versions / "later.py").write_text('revision = "later"\ndown_revision = "first"\n')
    assert release.schema_revision(tmp_path) == "later"


def test_image_inventory_can_select_an_isolated_build(monkeypatch):
    calls = []

    def inspect(args, **kwargs):
        calls.append(args[-1])
        return "sha256:" + "a" * 64 + "\n"

    monkeypatch.setattr(release.subprocess, "check_output", inspect)
    inventory = release.image_ids("audit")
    assert calls == [f"indexer-candidate-{service}:audit" for service in ("api", "web", "worker")]
    assert set(inventory) == set(calls)
    assert all(key.endswith(":local") for key in release.image_ids())


def test_open_gate():
    assert state({"P00": {"state": "verified"}}) == "candidate"
    assert not any(
        allowed(p)
        for p in [".env", "data/movie.mp4", "models/weights.bin", ".local/secrets", "apps/web/.env"]
    )
    assert allowed("uv.lock") and allowed("tests/test_p39_candidate.py")


def test_source_only_and_complete():
    for p in (
        "src/../.env",
        "apps/web/.env.local",
        "docs/private.json",
        "src/models/raw.bin",
        "apps/web/dist/private.js",
        ".local/log.json",
        "tests/users.db",
        "docs/old.key",
        "/README.md",
        "src/indexer/.auth.txt",
    ):
        assert not allowed(p)
    assert allowed("apps/web/public/platform.svg")
    assert allowed(".env.example")
    assert allowed("RUN.md")
    assert not allowed("personal-notes.md")
    phases = {
        f"P{i:02}": {"state": "verified", "blocked_by": [], "checks": [{"exit": 0}]}
        for i in range(40)
    }
    assert state(phases) == "candidate"
    phases["P12"]["blocked_by"] = ["provider"]
    assert state(phases) == "candidate"


def test_archive_covers_the_checkout():
    # Git is required by the packager. Include the actual committed file list
    # so an unreviewed addition cannot silently break the next candidate.
    if Path(".git").exists():
        files = release.snapshot("HEAD")
    else:
        # The unpacked candidate also carries its standalone fixture set.
        files = {name for name in release.ROOT_FILES if Path(name).is_file()}
    assert set(release.SYNTHETIC_IMAGES) <= set(files)
    assert {"profiles/ocr.lock", "profiles/rag.json", "docs/branch-heads.json"} <= set(files)
    assert "profiles/clip_models.json" in files
    assert "SECURITY.md" in files
    assert not allowed("SECURITY.private.md")
    assert not allowed("profiles/unreviewed.json")
    assert not allowed("profiles/model.safetensors")
    assert not allowed("docs/unreviewed.csv")
    assert not allowed("apps/web/gpu/new.png")


def test_architecture_pdfs_are_in_the_handoff():
    readme = Path("README.md").read_text(encoding="utf-8")
    for name in ("docs/architecture-guide.pdf", "docs/system-map.pdf"):
        assert allowed(name) and f"({name})" in readme
        data = Path(name).read_bytes()
        assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert not allowed("docs/unreviewed.pdf")


def test_replaced_picture_blocks_packaging(monkeypatch):
    archive = io.BytesIO()
    with ZipFile(archive, "w") as source:
        source.writestr("apps/web/gpu/avatar.png", b"unreviewed")
    monkeypatch.setattr(release, "git", lambda *args: archive.getvalue())
    with pytest.raises(ValueError, match="Unreviewed fixture"):
        release.snapshot("ignored")


def test_checkpoint_requires_the_verified_inputs(tmp_path, monkeypatch):
    import subprocess
    import sys

    from tools import checkpoint, verify

    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    Path(".gitignore").write_text(".local/\n")
    Path("docs").mkdir()
    source = Path("file.py")
    source.write_text("a = 1\n")
    monkeypatch.setattr(sys, "argv", ["verify", "P39"])
    monkeypatch.setattr(verify, "versions", dict)
    monkeypatch.setattr(verify, "gates", lambda *args: [["check"]])
    monkeypatch.setattr(verify, "run", lambda command: {"command": command, "exit": 0})
    assert verify.main() == 0
    source.write_text("a = 2\n")
    with pytest.raises(ValueError, match="inputs"):
        checkpoint.record("P39", "working", 1, "Test", [])
    assert not Path("docs/progress.json").exists()
    assert verify.main() == 0
    checkpoint.record("P39", "working", 1, "Test", [])
    logged = json.loads(Path(".local/checks/P39-local.json").read_text())
    phase = json.loads(Path("docs/progress.json").read_text())["phases"]["P39"]
    assert logged["inputs_sha256"] == phase["revision_or_diff_id"]

    def change(command):
        source.write_text("a = 3\n")
        return {"command": command, "exit": 0}

    monkeypatch.setattr(verify, "run", change)
    assert verify.main() != 0
    assert not json.loads(Path(".local/checks/P39-local.json").read_text())["passed"]


def test_release_requires_current_commands_and_matching_reviewed_receipts():
    from tools.verify import gates

    phases = {}
    files = {}
    for i in range(40):
        phase = f"P{i:02}"
        receipt = f"docs/receipts/{phase}.md"
        digest = f"{i + 1:064x}"
        checks = [
            {"command": [Path(cmd[0]).stem, *cmd[1:]], "exit": 0, "seconds": 0.1}
            for cmd in gates(phase)
        ]
        phases[phase] = {
            "state": "verified",
            "blocked_by": [],
            "revision_or_diff_id": digest,
            "checks": checks,
            "receipt": receipt,
        }
        log = {"passed": True, "open": [], "checks": checks, "inputs_sha256": digest}
        files[receipt] = (
            f"## {phase} · verified\n\nReviewed.\n\n```json\n{json.dumps(log)}\n```\n".encode()
        )
    assert state(phases, files) == "ready_for_review"
    assert state(phases, files | {"docs/other.md": b"unrelated"}) == "ready_for_review"
    phase = "P12"
    path = phases[phase]["receipt"]
    good = files.pop(path)
    assert state(phases, files) == "candidate"
    for broken in (
        b"malformed",
        good.removeprefix(b"## "),
        good.replace(b"P12", b"P13"),
        good.replace(b"verified", b"working"),
        good.replace(b'"open": []', b'"open": ["live"]'),
        good.replace(b'"passed": true', b'"passed": false'),
        good.replace(b'"exit": 0', b'"exit": 1'),
        good.replace(phases[phase]["revision_or_diff_id"].encode(), b"b" * 64),
        good.replace(b"```json", b"```json\n{"),
    ):
        assert state(phases, files | {path: good + b"\n" + broken}) == "candidate"
    files[path] = good
    for diff in (
        {"revision_or_diff_id": None},
        {"blocked_by": ["live"]},
        {"receipt": "docs/receipts/P13.md"},
        {"checks": [None]},
        {"rerun_required": True},
    ):
        assert state(phases | {phase: phases[phase] | diff}, files) == "candidate"
    # Even matching evidence for an obsolete command cannot clear a current gate.
    files[path] = good.replace(b"pytest", b"old-check")
    phases[phase]["checks"][0]["command"][2] = "old-check"
    assert state(phases, files) == "candidate"
    assert release.pending_review(phases, files) == ["P12"]


def test_marked_phase_resumes_and_requires_a_new_checkpoint(tmp_path, monkeypatch):
    import sys

    from tools import checkpoint, verify

    monkeypatch.chdir(tmp_path)
    Path("docs").mkdir()
    phases = {
        f"P{i:02}": {
            "state": "verified",
            "last_step": 1,
            "blocked_by": [],
            "receipt": f"docs/receipts/P{i:02}.md",
        }
        for i in range(40)
    }
    phases["P12"]["rerun_required"] = True
    path = Path("docs/progress.json")
    path.write_text(json.dumps({"phases": phases}))
    seen = []
    monkeypatch.setattr(verify, "versions", dict)
    monkeypatch.setattr(verify, "gates", lambda key, live: [[key]])

    def record(command):
        seen.append(command[0])
        return {"command": command, "exit": 0}

    monkeypatch.setattr(verify, "run", record)
    monkeypatch.setattr(sys, "argv", ["verify", "--resume"])
    assert verify.main() == 0
    assert seen == ["P11", "P12"]
    monkeypatch.setattr(sys, "argv", ["verify", "P12", "--profile", "live"])
    assert verify.main() != 0
    checkpoint.record("P12", "verified", 1, "Rechecked affected inputs", [])
    progress = json.loads(path.read_text())
    assert "rerun_required" not in progress["phases"]["P12"]
    assert progress["next"] is None


def test_ci_pins_node24_actions_for_both_jobs():
    import yaml

    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    actions = {}
    for name in ("local", "qualification"):
        uses = [s for s in jobs[name]["steps"] if "uses" in s]
        assert uses and uses[0]["uses"].startswith("actions/checkout@")
        assert uses[0]["with"]["persist-credentials"] is False
        for step in uses:
            action, rev = step["uses"].split("@")
            assert re.fullmatch("[0-9a-f]{40}", rev)
            if action in actions:
                assert step == actions[action]
            actions[action] = step
    assert actions["actions/setup-node"]["with"]["package-manager-cache"] is False
    assert actions["actions/setup-node"]["with"]["node-version"] == 24
    assert actions["astral-sh/setup-uv"]["with"]["version"] == "0.13.10"
    assert jobs["qualification"]["if"] == "github.event_name == 'workflow_dispatch'"
