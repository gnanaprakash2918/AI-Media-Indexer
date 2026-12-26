"""Attach verification logs to a reviewed step without inferring completeness."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def inputs_digest():
    """Identify the checkout, including uncommitted work and excluding receipt output."""
    digest = hashlib.sha256()
    if Path(".git").exists():
        paths = (
            subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"])
            .decode()
            .split("\0")
        )
    else:
        # An unpacked candidate has no Git index. Use its source inventory.
        from tools.release import allowed

        paths = [p.as_posix() for p in Path(".").rglob("*") if allowed(p.as_posix())]
    for name in sorted(set(paths)):
        path = Path(name)
        if not path.is_file() or name == "docs/progress.json" or name.startswith("docs/receipts/"):
            continue
        data = path.read_bytes()
        if b"\0" not in data:
            data = data.replace(b"\r\n", b"\n")
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def needs_verification(row):
    return (
        row.get("state") != "verified"
        or row.get("rerun_required", False) is not False
        or row.get("blocked_by") != []
    )


def record(key, state, step, note, blockers):
    log = json.loads(Path(f".local/checks/{key}-local.json").read_text())
    verified = log.get("inputs_sha256")
    if not verified or verified != inputs_digest():
        raise ValueError(f"Verification inputs changed or missing. Rerun tools.verify {key}")
    if not log["passed"] and state in ("verified", "local_pass"):
        raise ValueError("Failed gate")
    if state == "verified" and blockers:
        raise ValueError("Open gate")
    path = Path("docs/progress.json")
    progress = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "schema": 1,
            "phases": {
                f"P{i:02}": {
                    "state": "pending",
                    "last_step": 0,
                    "checks": [],
                    "blocked_by": [],
                    "revision_or_diff_id": None,
                    "receipt": f"docs/receipts/P{i:02}.md",
                }
                for i in range(40)
            },
        }
    )
    phase = progress["phases"][key]
    if state == "verified":
        phase.pop("rerun_required", None)
    phase.update(
        state=state,
        last_step=step,
        revision_or_diff_id=verified,
        checks=log["checks"],
        blocked_by=blockers,
    )
    progress["next"] = next(
        (k for k, v in progress["phases"].items() if needs_verification(v)), None
    )
    receipt = Path(phase["receipt"])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("a", encoding="utf-8") as out:
        if out.tell():
            out.write("\n")
        out.write(f"## {key} · {state}\n\n{note}\n\n")
        out.write(
            "Rollback uses the previous code checkpoint with current policy and retained volumes.\n\n"
        )
        out.write("```json\n" + json.dumps({"open": blockers, **log}, indent=2) + "\n```\n")
    path.with_suffix(".tmp").write_text(json.dumps(progress, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("state", choices=["verified", "blocked", "working", "local_pass"])
    parser.add_argument("step", type=int)
    parser.add_argument("note")
    parser.add_argument("blockers", nargs="*")
    record(**vars(parser.parse_args()))
