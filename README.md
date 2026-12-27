<img src="docs/motion/mark.svg" width="42" height="42" align="left" alt="">

# Media Indexer

Search a recording by words, sounds or scenes, then jump to the matching moment and review the evidence.

<a href="https://github.com/gnanaprakash2918/AI-Media-Indexer/raw/refs/heads/main/docs/motion/studio.mp4">
  <picture>
    <source media="(prefers-reduced-motion: no-preference)" srcset="docs/motion/studio.gif">
    <img src="docs/motion/studio.png" width="896" alt="The dashboard shows three synthetic recordings with their durations and available evidence in grid view.">
  </picture>
</a>

[Download the 15-second demo](https://github.com/gnanaprakash2918/AI-Media-Indexer/raw/refs/heads/main/docs/motion/studio.mp4) · [System architecture](docs/architecture.md) · [UI motion diagram](docs/motion.md) · [Quick start](#setup)

The silent 1080p demo uses synthetic recordings and illustrated thumbnails.

**Local development candidate.** The local owner can approve reviewed non-personal recordings with optional subtitles. Start with the fixture below, then [set up local models](docs/model-setup.md) or [switch checkpoints](docs/model-setup.md#switch-models). See [operations](docs/operations.md), [limits](docs/limitations.md), [release handoff](docs/release.md) and [resume instructions](docs/progress.md).

For color-coded API, worker, web and browser diagnostics, see [logging and troubleshooting](docs/runbooks/logging.md). Set `$env:INDEXER_LOG_LEVEL = "DEBUG"` before starting a service for detailed events. Set the browser level separately under **Settings → Workspace**.

Open **Faces & voices** to [review automatic groups](docs/ui.md#automatic-face-and-voice-groups). Face tracking and voice separation group similar tracks locally within each approved recording. For older indexes, **Group similar** compares untouched tracks and preserves manual edits.

## Architecture

Read the [end-to-end architecture](docs/architecture.md) for the request and worker flows, data model, permissions, search ranking, review, recovery and HTTP inventory. It traces the **Blue Lantern** fixture from upload to a cited moment and separates local behavior from open release work.

[![How the studio, API, worker and private stores turn a reviewed recording into a searchable, playable moment](docs/architecture.svg)](docs/architecture.svg)

The [indexing benchmark](docs/indexing-benchmark.svg) shows one synthetic 75-second video with all six analyses enabled. Its timings exclude upload and on-demand mask tracking.

The [repository audit](docs/repository-audit.md) ranks findings across nine categories and includes synthetic checks for graph completeness, upload recovery and search paging. See the [production readiness audit](docs/production-audit.md) for the release blockers, UI findings, next engineering work and a short demo. The [architecture audit](docs/architecture.md#architecture-audit) and [performance measurements](docs/evaluation.md#search-job-history-and-connection-use) cover implementation trade-offs and test conditions.

Download the [architecture guide (19-page PDF)](docs/architecture-guide.pdf) or the [system map (one-page PDF)](docs/system-map.pdf).

## Setup

Install Git, Docker Compose, FFmpeg with libx264 and FFprobe. Run `uv sync --locked` with Python 3.12 and `npm --prefix apps/web ci` with Node 22.12+. Use `npm.cmd` in PowerShell if script execution is disabled.
Install Chromium with `npx playwright install chromium` in apps/web.
Run `uv run python -m tools.verify P00` for the wheel, server and browser gate.
See [BUILD.md](BUILD.md) for phase contracts. The [branch comparison](docs/branch-comparison.md) maps shared features and open differences across all pinned revisions. See the [studio guide](docs/ui.md) for optional analysis during upload, combined search, sequence search and the graph.

## Local fixture workflow

After the one-time setup, use [start.cmd](start.cmd) on Windows or [start.sh](start.sh) on Linux to launch the API, worker and web app in separate terminals. See [Windows instructions](RUN.md#start-in-separate-terminals) and [Linux instructions](RUN.md#linux).

From the repository root, after the locked installs above, run these once in order.

```sh
uv run python -m tools.dev init
uv run python -m tools.dev storage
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

With `AUTH_MODE=local` the studio opens automatically as the local owner. Keep access restricted to loopback. Follow [model setup](docs/models.md). In local owner mode installed visual and multilingual encoders are enabled by default. An explicit `LOCAL_RETRIEVAL=false` disables them. Keep the same setting on the API and worker. Choose **Ingest media**, drop `lantern.mp4` and `lantern.srt` from `.local/fixtures`, then choose **Start upload** and **Approve and index**. **All available** selects the installed analyses for your review. Wait for the core job to commit and check the individual jobs under **Multimodal indexing**. On the dashboard, check the actual frame and cue counts. A silent video can have searchable frames and zero cues.

Open **Search → All media** and describe a scene in your own words. **Visual matches** reports the searched frame count and links to individual sampled times. Choose **Video frames** to search by image similarity alone. See the [silent-video test](apps/web/gpu/visual.spec.ts) for a reproducible example.

Open **Video insights** below a recording to jump between keywords, repeated phrases, topic excerpts and track occurrences. The [insights guide](docs/video-insights.md) covers the reviewed JSON download, how intervals are counted and the comparison with Azure AI Video Indexer.

Open **Search**, enter `"Blue Lantern"` including the quotes and press Enter. The result opens the paused video at four seconds. In **Graph**, select a subtitle to inspect linked moments and their recordings. Click a time range to open review. **Back to graph** restores the focus, filter and hop setting. See the [UI checklist](docs/ui.md) for the current scope and remaining work.

Explicitly save a search with **Save search**. The saved definition is encrypted for your account and library. Keep `.local/query.key` private and backed up. Rerunning uses current access checks. The trash icon removes your definition.

Stop the three foreground processes and run `docker compose --env-file .env -f infra/compose.yaml stop`. Keep the volumes, .local and .env together. On restart use `uv run python -m tools.dev storage` to pick up [existing volumes](RUN.md#docker-storage) and upgrade migrations before starting the services. See [progress](docs/progress.json) for remaining acceptance work.
