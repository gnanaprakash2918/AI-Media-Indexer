# Media Indexer

**Local development candidate.** The supported intake is the generated synthetic MP4 and SRT. Start with the fixture below, then follow [GPU model setup](docs/models.md) to enable local comparisons. See [operations](docs/operations.md), [limits](docs/limitations.md), [release handoff](docs/release.md) and [resume instructions](docs/progress.md).

Run `uv sync --locked` with Python 3.12 and `npm --prefix apps/web ci` with Node 22.12+. Use `npm.cmd` in PowerShell if script execution is disabled.
Install Chromium with `npx playwright install chromium` in apps/web.
Run `uv run python -m tools.verify P00` for the wheel, server and browser gate.
See [BUILD.md](BUILD.md) for the phase contracts.

## Local fixture workflow

Use Git, Docker Compose, FFmpeg with libx264 and FFprobe. From the repository root, after the locked installs above, run these once in order.

```sh
uv run python -m tools.dev init
docker compose --env-file .env -f infra/compose.yaml up -d --wait
docker compose --env-file .env -f infra/compose.yaml wait bucket
uv run alembic upgrade head
uv run python -m tools.make_fixture --out .local/fixtures
uv run python -m tools.dev seed
uv run python -m tools.verify --through P07
```

The browser tests start their own API, worker and Vite on loopback ports 18000 and 15173. For interactive use, run these in separate terminals.

```sh
uv run uvicorn indexer.api.main:app --no-proxy-headers --host 127.0.0.1 --port 18001 --no-access-log
uv run python -m indexer.worker
npm --prefix apps/web run dev -- --host localhost --port 5173 --strictPort
```

Open [localhost:5173](http://localhost:5173/) when `/health/ready` returns ready. The interactive API uses loopback port 18001. Leave 18000 and 15173 free for Playwright. To use another API port, change the uvicorn command and set `$env:API_URL` to the matching loopback URL in the Vite terminal before launch. `uv run python -m tools.dev smoke` checks the default interactive port.

Open the Vite URL, enter as reviewer, choose Studio and Import. Select lantern.mp4 and lantern.srt from .local/fixtures. Start upload, approve the synthetic fixture and wait for committed. In Search enter "Blue Lantern" including the quotes. Play moment opens the paused video at 4 seconds. The fixture has no audio. Only the exact generated file pair qualifies for approval. Use synthetic inputs only.

Explicitly save a search with **Save search**. The saved definition is encrypted for your account and library. Keep `.local/query.key` private and backed up. Rerunning uses current access checks. The trash icon removes your definition.

Stop the three foreground processes and run `docker compose --env-file .env -f infra/compose.yaml stop`. Keep the volumes, .local and .env together. On restart bring Compose up and upgrade migrations before starting the services. See [progress](docs/progress.json) for remaining acceptance work.
