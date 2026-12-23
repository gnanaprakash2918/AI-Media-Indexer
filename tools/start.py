"""Start an initialized local checkout in three independent terminals."""

import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = sys.platform == "win32"
API_URL = "http://127.0.0.1:18001"
WEB_URL = "http://localhost:5173"


def check_ports():
    for port in (18001, 5173):
        try:
            connection = socket.create_connection(("localhost", port), timeout=0.5)
        except OSError:
            continue
        connection.close()
        raise RuntimeError(f"Port {port} is in use. Check existing terminals before restarting.")


def wait_ready(url):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{url}/health/ready", timeout=3, trust_env=False)
            if response.status_code == 200 and response.json().get("status") == "ready":
                return
        except (httpx.RequestError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"{url} did not become ready. Check the open terminals for errors.")


def choose_terminal():
    if WINDOWS:
        if not shutil.which("powershell.exe"):
            raise RuntimeError("Windows PowerShell is missing from PATH.")
        return ["powershell.exe", "-NoProfile", "-NoExit", "-Command"]
    if not os.getenv("SSH_CONNECTION") and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        for program, flag in (
            ("gnome-terminal", "--"),
            ("konsole", "-e"),
            ("xfce4-terminal", "-x"),
            ("x-terminal-emulator", "-e"),
            ("xterm", "-e"),
        ):
            if shutil.which(program):
                return [program, flag]
    if shutil.which("tmux"):
        # Keep service settings independent of an existing user's tmux server.
        return ["tmux", "-L", "media-indexer"]
    raise RuntimeError("Install tmux or start from a supported Linux desktop terminal.")


def terminal(console, name, command, **environment):
    title = f"Media Indexer - {name}"
    env = {**os.environ, **environment}
    if WINDOWS:
        subprocess.Popen(
            [*console, f"$Host.UI.RawUI.WindowTitle = '{title}'; {command}"],
            cwd=ROOT,
            env=env,
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    elif console[0] == "tmux":
        if name == "API":
            action = ["new-session", "-d", "-s", "media-indexer"]
        else:
            action = ["new-window", "-d", "-t", "media-indexer:"]
        # New windows reuse the server's environment, so set web overrides explicitly.
        overrides = [f"{key}={value}" for key, value in environment.items()]
        subprocess.run(
            [
                *console,
                *action,
                "-n",
                name,
                "-c",
                str(ROOT),
                "env",
                *overrides,
                *shlex.split(command),
            ],
            check=True,
            cwd=ROOT,
        )
        if name == "API":
            print("Attach with tmux -L media-indexer attach", flush=True)
    else:
        script = f"printf '\\033]0;{title}\\007'; {command}; exec sh"
        subprocess.Popen([*console, "sh", "-c", script], cwd=ROOT, env=env, start_new_session=True)


def preflight():
    npm = "npm.cmd" if WINDOWS else "npm"
    vite = "vite.cmd" if WINDOWS else "vite"
    for name in (
        ".env",
        ".local/s3.json",
        ".local/query.key",
        f"apps/web/node_modules/.bin/{vite}",
    ):
        if not (ROOT / name).is_file():
            raise RuntimeError(f"Missing {name}. See the setup instructions in README.md.")
    for program in ("docker", npm, "node", "ffmpeg", "ffprobe"):
        if not shutil.which(program):
            raise RuntimeError(f"Cannot find {program} on PATH. See RUN.md.")
    console = choose_terminal()
    check_ports()
    return console, npm


def prepare_storage():
    print("Starting storage...", flush=True)
    docker = subprocess.run(
        ["docker", "info"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=ROOT,
    )
    if docker.returncode:
        if not WINDOWS:
            raise RuntimeError("Cannot reach Docker. Check docker info and start the daemon.")
        subprocess.run(["docker", "desktop", "start"], check=True, cwd=ROOT)
    compose = ["docker", "compose", "--env-file", ".env", "-f", "infra/compose.yaml"]
    subprocess.run(
        [*compose, "up", "-d", "--wait", "postgres", "qdrant", "objects"], check=True, cwd=ROOT
    )
    subprocess.run([*compose, "run", "--rm", "--no-deps", "bucket"], check=True, cwd=ROOT)
    print("Applying pending database migrations...", flush=True)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True, cwd=ROOT)


def launch():
    console, npm = preflight()
    prepare_storage()
    print("Starting API...", flush=True)
    terminal(
        console,
        "API",
        "uv run --locked uvicorn indexer.api.main:app --no-proxy-headers "
        "--host 127.0.0.1 --port 18001 --no-access-log",
    )
    wait_ready(API_URL)
    print("Starting worker and web app...", flush=True)
    terminal(console, "Worker", "uv run --locked python -m indexer.worker")
    terminal(
        console,
        "Web",
        f"{npm} --prefix apps/web run dev -- --host localhost --port 5173 --strictPort",
        API_URL=API_URL,
    )
    wait_ready(WEB_URL)
    print(f"Open {WEB_URL} in your browser. Keep the three service windows open.")


if __name__ == "__main__":
    try:
        launch()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Startup failed. {exc}")
