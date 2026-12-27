"""Run the selected checks. A successful local suite alone never qualifies a release."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from tools.checkpoint import inputs_digest, needs_verification

NPM = ["npm", "--prefix", "apps/web", "run"]
PY = [sys.executable, "-m"]
SUITES = {
    "P34": [
        "tests/test_p34_evaluation.py",
        "tests/test_p34_labels.py",
        "tests/test_p34_inventory.py",
        "tests/test_p34_relevance.py",
        "tests/test_p34_rag.py",
    ],
    "P35": ["tests/test_p35_budget.py", "tests/test_p35_pipeline.py"],
    "P36": ["tests/test_p36_restore.py"],
    "P37": [
        "tests/test_p37_telemetry.py",
        "tests/test_p37_logging.py",
        "tests/test_p37_metrics.py",
    ],
    "P38": ["tests/test_p38_rehearsal.py"],
    "P39": ["tests/test_p39_candidate.py", "tests/test_p39_start.py"],
    **{f"P{i}": [] for i in range(24, 34)},
    "P24": ["tests/test_p24_library.py"],
    "P30": ["tests/test_p30_follow.py"],
    "P31": ["tests/test_p31_boundaries.py"],
    "P33": ["tests/test_p33_exports.py", "tests/test_p33_regions.py"],
    "P27": ["tests/test_p27_saved.py"],
    "P28": ["tests/test_p28_sprites.py"],
    "P25": ["tests/test_p25_jobs.py"],
    "P16": ["tests/test_p16_turns.py"],
    "P17": [
        "tests/test_p17_tracks.py",
        "tests/test_p17_auto_groups.py",
        "tests/test_p17_regroup.py",
    ],
    "P18": ["tests/test_p18_masks.py"],
    "P19": ["tests/test_p19_attribution.py"],
    "P20": ["tests/test_p20_graph.py", "tests/test_p20_insights.py"],
    "P21": [
        "tests/test_p21_predicates.py",
        "tests/test_p21_sequence.py",
        "tests/test_p21_agent.py",
        "tests/test_p21_aggregate.py",
    ],
    "P22": [
        "tests/test_p22_fusion.py",
        "tests/test_p22_relevance.py",
        "tests/test_p22_scope.py",
        "tests/test_p22_tracks.py",
        "tests/test_p22_agent.py",
        "tests/test_p22_transports.py",
        "tests/test_p22_rag.py",
        "tests/test_p22_pages.py",
        "tests/test_p22_rerank.py",
        "tests/test_p22_clips.py",
    ],
    "P23": ["tests/test_p23_live.py"],
    "P08": ["tests/test_p08_decode.py"],
    "P09": ["tests/test_p09_sampler.py"],
    "P10": [
        "tests/test_p10_providers.py",
        "tests/test_p10_setup_models.py",
        "tests/test_p10_councils.py",
    ],
    "P11": ["tests/test_p11_speech.py"],
    "P12": ["tests/test_p12_spaces.py", "tests/test_p12_local.py", "tests/test_p12_clips.py"],
    "P13": ["tests/test_p13_perception.py"],
    "P14": ["tests/test_p14_segments.py", "tests/test_p14_summary.py"],
    "P15": ["tests/test_p15_refine.py"],
    "P06": ["tests/test_p06_upload.py", "tests/test_p06_links.py"],
    "P07": ["tests/test_p07_subtitles.py"],
    "P05": [],
    "P04": ["tests/test_p04_jobs.py"],
    "P03": ["tests/test_p03_access.py", "tests/test_p03_oidc.py"],
    "P02": ["tests/test_p02_storage.py"],
    "P00": ["tests/test_p00_bootstrap.py"],
    "P01": ["tests/test_p01_clock.py"],
}
EXTRA = {
    "P17": [NPM + ["e2e", "--", "p17"]],
    "P22": [PY + ["mypy", "src/indexer"]],
    "P35": [NPM + ["test", "--", "Workspace", "resultOrder"]],
    "P37": [NPM + ["test", "--", "telemetry"], NPM + ["e2e", "--", "p37"]],
    **{f"P{i}": [NPM + ["e2e", "--", f"p{i}"]] for i in range(24, 34)},
    "P32": [NPM + ["test", "--", "context"], NPM + ["e2e", "--", "p32"]],
    "P06": [NPM + ["e2e", "--", "p06"]],
    "P07": [NPM + ["e2e", "--", "p07"]],
    "P05": [NPM + ["typecheck"], NPM + ["e2e", "--", "p05"]],
    "P01": [NPM + ["test", "--", "p01", "presentation"]],
    "P00": [
        PY + ["tools.wheel"],
        NPM + ["typecheck"],
        NPM + ["test"],
        NPM + ["build"],
        NPM + ["e2e", "--", "p00"],
    ],
}
LIVE = {
    "P10": [PY + ["tools.models", "check", "--profile", "base"]],
    "P38": [PY + ["tools.rehearse", "--profile", profile] for profile in ("base", "plus", "live")],
}


def gates(phase: str, live: bool = False):
    if phase not in SUITES:
        raise ValueError(f"Unregistered phase {phase}")
    checks = [PY + ["pytest", "-q", *SUITES[phase]]] if SUITES[phase] else []
    checks.extend(EXTRA.get(phase, []))
    if live:
        checks.extend(LIVE.get(phase, []))
    return checks


def run(command):
    start = time.monotonic()
    executable = shutil.which(command[0])
    if not executable:
        raise ValueError(f"Missing tool {command[0]}")
    print("+", *command, flush=True)
    result = subprocess.run([executable, *command[1:]], check=False)
    return {
        "command": [Path(command[0]).stem, *command[1:]],
        "exit": result.returncode,
        "seconds": round(time.monotonic() - start, 3),
    }


def versions():
    result = {}
    missing = []
    for name in ("git", "python", "uv", "node", "npm", "ffmpeg", "ffprobe", "docker"):
        args = ["-version"] if name.startswith("ff") else ["--version"]
        if name == "docker":
            args = ["compose", "version"]
        binary = shutil.which(name)
        try:
            lines = (
                subprocess.check_output(
                    [binary, *args], text=True, stderr=subprocess.STDOUT, timeout=15
                ).splitlines()
                if binary
                else []
            )
        except (OSError, subprocess.SubprocessError):
            lines = []
        if not lines:
            missing.append("docker compose" if name == "docker" else name)
        else:
            result[name] = lines[0]
    if missing:
        raise ValueError("Missing or unusable prerequisites: " + ", ".join(missing))
    return result


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    ids = [f"P{i:02}" for i in range(40)]
    choice.add_argument("phase", nargs="?", choices=ids)
    choice.add_argument("--through", choices=ids)
    choice.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", choices=["local", "live"], default="local")
    args = parser.parse_args()
    selected = ids[: ids.index(args.through) + 1] if args.through else [args.phase]
    if args.resume:
        progress = json.loads(Path("docs/progress.json").read_text())
        index = next(
            (i for i, key in enumerate(ids) if needs_verification(progress["phases"][key])),
            len(ids),
        )
        selected = ids[max(0, index - 1) : index + 1]
        if index < len(ids):
            phase = progress["phases"][ids[index]]
            print("Resuming", ids[index], "after step", phase["last_step"], flush=True)
            for blocker in phase["blocked_by"]:
                print("Open:", blocker)
    env = None
    out = Path(".local/checks")
    out.mkdir(parents=True, exist_ok=True)
    for key in selected:
        log = {"environment": {}, "checks": [], "passed": False}
        try:
            if env is None:
                env = versions()
            log["environment"] = env
            log["inputs_sha256"] = inputs_digest()
            for command in gates(key, args.profile == "live"):
                check = run(command)
                log["checks"].append(check)
                if check["exit"]:
                    return check["exit"]
            if args.profile == "live":
                progress = json.loads(Path("docs/progress.json").read_text())
                if needs_verification(progress["phases"][key]):
                    raise ValueError(f"{key} still has open acceptance criteria")
            if inputs_digest() != log["inputs_sha256"]:
                raise ValueError(f"{key} inputs changed during verification")
            log["passed"] = True
        except ValueError as exc:
            log["error"] = str(exc)
            print(exc, file=sys.stderr)
            return 2
        finally:
            (out / f"{key}-{args.profile}.json").write_text(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
