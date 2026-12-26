import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    target = Path(directory)
    for path in ("pyproject.toml", "uv.lock", ".python-version"):
        shutil.copy(path, target)
    shutil.copytree("src", target / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for path in ("package.json", "package-lock.json"):
        shutil.copy(Path("apps/web") / path, target)
    subprocess.run(["uv", "sync", "--locked"], cwd=target, check=True)
    subprocess.run(
        [shutil.which("npm") or "npm", "ci", "--no-audit", "--no-fund"], cwd=target, check=True
    )
