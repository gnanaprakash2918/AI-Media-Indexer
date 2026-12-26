import sys

import pytest
from fastapi.testclient import TestClient

from indexer.api.main import create_app
from tools.verify import gates, run


def test_live():
    assert TestClient(create_app()).get("/health/live").json() == {"status": "alive"}


def test_failure():
    assert run([sys.executable, "-c", "raise SystemExit(19)"])["exit"] == 19
    with pytest.raises(ValueError):
        gates("P40")


def test_missing_tools_replace_old_result(tmp_path, monkeypatch):
    import json
    import subprocess

    from tools import verify

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["verify", "P00"])
    monkeypatch.setattr(verify, "inputs_digest", lambda: "snapshot")
    monkeypatch.setattr(
        verify.shutil, "which", lambda tool: None if tool in {"node", "ffmpeg"} else tool
    )

    def probe(args, **kwargs):
        if args[0] == "docker":
            raise subprocess.CalledProcessError(1, args)
        return "ok"

    monkeypatch.setattr(verify.subprocess, "check_output", probe)
    path = tmp_path / ".local/checks/P00-local.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"passed":true}')
    assert verify.main() == 2
    log = json.loads(path.read_text())
    assert not log["passed"] and not log["checks"]
    assert all(name in log["error"] for name in ("node", "ffmpeg", "docker compose"))
