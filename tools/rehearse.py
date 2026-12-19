"""Validate independent operator receipts. Never open or transmit raw media."""

import argparse
import json
import re
from pathlib import Path

from .canary import compare
from .models import check


def qualify(row):
    if row.get("synthetic") is not False or row.get("duration_ms") != 432000000:
        raise ValueError("One continuous real 120-hour source required")
    for key in (
        "continuous",
        "audio",
        "variable_rate",
        "approved",
        "short_collection",
        "concurrent_load",
        "interrupted",
        "hour_100_audited",
        "browser_journey",
        "current_denials",
        "operator_approved",
        "isolated",
        "oidc",
    ):
        if row.get(key) is not True:
            raise ValueError(f"Missing rehearsal evidence for {key}")


def compare_cores(reference, resumed):
    if len(reference) != 720 or len(resumed) != 720:
        raise ValueError("Expected 720 complete 600-second cores")
    for i, (a, b) in enumerate(zip(reference, resumed, strict=True)):
        if not isinstance(a, str) or not re.fullmatch("[0-9a-f]{64}", a) or a != b:
            raise ValueError(f"Core {i} mismatch")


def validate(profile, path):
    if not path or not path.is_file():
        raise ValueError("Missing authorized 120-hour rehearsal receipt for " + profile)
    row = json.loads(path.read_bytes())
    if row.get("profile") != profile:
        raise ValueError("Profile mismatch")
    qualify(row)
    check(profile)
    compare_cores(row["reference_cores"], row["resumed_cores"])
    if failures := compare(row["baseline"], row["candidate"]):
        raise ValueError("Regressions in " + ", ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["plus", "base", "live"], required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipt = args.receipt or Path(".local/rehearsals", args.profile + ".json")
    try:
        validate(args.profile, receipt)
    except (KeyError, ValueError, OSError) as error:
        raise SystemExit("Rehearsal blocked. " + str(error)) from None
    print("Receipt consistency checks passed. Independent approval and signature review required.")
