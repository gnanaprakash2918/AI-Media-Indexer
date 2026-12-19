"""Snapshot the isolated development database without transferring application credentials."""

import argparse
import subprocess
from pathlib import Path

from indexer.db.session import settings

PSQL = [
    "docker",
    "compose",
    "--env-file",
    ".env",
    "-f",
    "infra/compose.yaml",
    "exec",
    "-T",
    "postgres",
]


def backup(destination: Path):
    if settings.profile != "fixture":
        raise PermissionError("Development only")
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "state.dump").open("xb") as out:
        subprocess.run(
            [*PSQL, "pg_dump", "-U", "indexer", "-Fc", "--exclude-table-data=sessions", "indexer"],
            stdout=out,
            check=True,
        )
    (destination / "complete").touch(exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    backup(parser.parse_args().out)
