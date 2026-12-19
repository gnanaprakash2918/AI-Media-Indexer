"""Install a wheel in an isolated environment away from the checkout."""

import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as scratch:
    target = Path(scratch)
    subprocess.run(["uv", "build", "--wheel", "--out-dir", scratch], check=True)
    wheel = next(target.glob("*.whl"))
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--isolated",
            "--python",
            "3.12",
            "--with",
            str(wheel),
            "python",
            "-I",
            "-c",
            "from indexer.api.main import app; print(app.title)",
        ],
        cwd=target,
        check=True,
    )
