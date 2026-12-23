"""Exercise local startup without starting services or opening windows."""

import subprocess
from unittest.mock import Mock

import httpx
import pytest

from tools import release, start


def test_launcher_is_in_the_candidate():
    assert release.allowed("start.cmd")
    assert release.allowed("start.sh")
    assert release.allowed("tools/start.py")
    script_info = release.archive_entry("start.sh")
    assert script_info.create_system == 3
    assert (script_info.external_attr >> 16) & 0o111 == 0o111
    for script in ("start.cmd", "start.sh"):
        assert "uv run --locked python -m tools.start" in (start.ROOT / script).read_text()


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(start, "WINDOWS", True)
    root = tmp_path / "checkout with spaces"
    for name in (
        ".env",
        ".local/s3.json",
        ".local/query.key",
        "apps/web/node_modules/.bin/vite.cmd",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(start, "ROOT", root)
    (root / "apps/web/node_modules/.bin/vite").touch()
    monkeypatch.setattr(start.shutil, "which", lambda name: name)
    monkeypatch.setattr(start, "check_ports", Mock())
    monkeypatch.setattr(subprocess, "CREATE_NEW_CONSOLE", 16, raising=False)
    events = Mock()
    events.run.return_value.returncode = 0
    monkeypatch.setattr(subprocess, "run", events.run)
    monkeypatch.setattr(subprocess, "Popen", events.window)
    monkeypatch.setattr(start, "wait_ready", events.ready)
    return events


def test_linux_desktop_uses_three_terminals(launcher, monkeypatch):
    monkeypatch.setattr(start, "WINDOWS", False)
    monkeypatch.setenv("DISPLAY", ":1")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    start.launch()
    assert launcher.window.call_count == 3
    for call in launcher.window.call_args_list:
        assert call.args[0][0] in {"x-terminal-emulator", "gnome-terminal"}
        assert "creationflags" not in call.kwargs
        assert call.kwargs["cwd"] == start.ROOT
    assert launcher.window.call_args.kwargs["env"]["API_URL"] == start.API_URL


def test_linux_ssh_uses_named_tmux_windows(launcher, monkeypatch):
    monkeypatch.setattr(start, "WINDOWS", False)
    monkeypatch.setenv("SSH_CONNECTION", "remote")
    monkeypatch.setenv("DISPLAY", ":1")
    start.launch()
    launcher.window.assert_not_called()
    commands = [c.args[0] for c in launcher.run.call_args_list if c.args[0][0] == "tmux"]
    assert [cmd[cmd.index("-n") + 1] for cmd in commands] == ["API", "Worker", "Web"]
    assert "new-session" in commands[0] and "new-window" in commands[1]
    assert "API_URL=http://127.0.0.1:18001" in commands[-1]
    assert "npm" in commands[-1]


def test_no_terminal_fails_before_preparing_storage(launcher, monkeypatch):
    monkeypatch.setattr(start, "WINDOWS", False)
    monkeypatch.setenv("SSH_CONNECTION", "remote")
    monkeypatch.setattr(start.shutil, "which", lambda name: None if name == "tmux" else name)
    with pytest.raises(RuntimeError, match="tmux"):
        start.launch()
    launcher.run.assert_not_called()


def test_missing_setup_leaves_data_alone(launcher, monkeypatch, tmp_path):
    monkeypatch.setattr(start, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="Missing .env"):
        start.launch()
    launcher.run.assert_not_called()
    launcher.window.assert_not_called()


def test_launch_order_and_windows(launcher):
    start.launch()
    assert [call[0] for call in launcher.mock_calls] == [
        "run",
        "run",
        "run",
        "run",
        "window",
        "ready",
        "window",
        "window",
        "ready",
    ]
    probe, up, bucket, migrate = launcher.run.call_args_list
    assert probe.args[0][:2] == ["docker", "info"]
    assert up.args[0][-6:] == ["up", "-d", "--wait", "postgres", "qdrant", "objects"]
    assert bucket.args[0][-4:] == ["run", "--rm", "--no-deps", "bucket"]
    assert migrate.args[0][-3:] == ["alembic", "upgrade", "head"]
    for call in (up, bucket, migrate):
        assert call.kwargs["check"] and call.kwargs["cwd"] == start.ROOT
    api, worker, web = launcher.window.call_args_list
    for window in (api, worker, web):
        assert window.kwargs["creationflags"] == subprocess.CREATE_NEW_CONSOLE
        assert window.kwargs["cwd"] == start.ROOT
        assert "-NoExit" in window.args[0]
    assert "uvicorn indexer.api.main:app" in api.args[0][-1]
    assert "--host 127.0.0.1 --port 18001" in api.args[0][-1]
    assert "python -m indexer.worker" in worker.args[0][-1]
    assert "npm.cmd --prefix apps/web run dev -- --host localhost --port 5173" in web.args[0][-1]
    assert web.kwargs["env"]["API_URL"] == "http://127.0.0.1:18001"
    assert [call.args[0] for call in launcher.ready.call_args_list] == [
        "http://127.0.0.1:18001",
        "http://localhost:5173",
    ]


def test_failed_migration_opens_no_windows(launcher):
    launcher.run.side_effect = [
        Mock(returncode=0),
        None,
        None,
        subprocess.CalledProcessError(1, "alembic"),
    ]
    with pytest.raises(subprocess.CalledProcessError):
        start.launch()
    launcher.window.assert_not_called()


def test_unready_api_blocks_worker_and_web(launcher):
    launcher.ready.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        start.launch()
    assert launcher.window.call_count == 1


def test_waits_for_ready_response(monkeypatch):
    responses = [
        httpx.ConnectError("starting"),
        httpx.Response(503),
        httpx.Response(200, json={"status": "ready"}),
    ]
    get = Mock(side_effect=responses)
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(start.time, "sleep", lambda _: None)
    start.wait_ready("http://localhost:5173")
    assert get.call_count == 3
    assert get.call_args.args[0] == "http://localhost:5173/health/ready"
