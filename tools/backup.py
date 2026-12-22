"""Snapshot the isolated development database without transferring application credentials."""

import argparse
import re
import subprocess
from pathlib import Path

from sqlalchemy.engine import make_url

from indexer.db.session import settings

COMPOSE = [
    "docker",
    "compose",
    "--env-file",
    ".env",
    "-f",
    "infra/compose.yaml",
]
PSQL = [*COMPOSE, "exec", "-T", "postgres"]


def fixture_database() -> str:
    """Ensure the SQL client and the Compose commands address the same local server."""
    url = make_url(settings.database_url)
    if (
        settings.profile != "fixture"
        or url.host != "127.0.0.1"
        or url.username != "indexer"
        or url.query
        or not url.database
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,62}", url.database)
    ):
        raise PermissionError("Local Compose fixture database required")
    address = subprocess.check_output([*COMPOSE, "port", "postgres", "5432"], text=True)
    if address.strip() != f"{url.host}:{url.port or 5432}":
        raise PermissionError("Database does not match the local Compose service")
    return url.database


def backup(destination: Path):
    database = fixture_database()
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "state.dump").open("xb") as out:
        subprocess.run(
            [*PSQL, "pg_dump", "-U", "indexer", "-Fc", "--exclude-table-data=sessions", database],
            stdout=out,
            check=True,
        )
    (destination / "complete").touch(exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    backup(parser.parse_args().out)
