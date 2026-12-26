# Run AI Media Indexer

Choose [Windows](#start-in-separate-terminals) or [Linux](#linux). Both launchers use the current checkout, its existing configuration and Docker volumes. They apply pending migrations. Follow the [upgrade and backup instructions](docs/operations.md#upgrading-an-existing-fixture) before starting an existing library on a new version.

## Start in separate terminals

On Windows, complete [First run](#first-run) once for a new checkout.

Double-click **`start.cmd`** or run it from the repository root.

```powershell
.\start.cmd
```

The launcher checks ports 18001 and 5173, starts Docker Desktop if needed, brings up storage, checks the bucket and applies pending database migrations. It opens three PowerShell windows named **API**, **Worker** and **Web**. The worker and web app start once the API is ready. Open **[http://localhost:5173](http://localhost:5173/)** when the Web window shows the address.

Leave the three service windows open. To stop, wait for active jobs to finish, then press **Ctrl+C** in each window. [Stop storage separately](#stop-without-deleting-data). If startup fails, check the terminal errors and stop any services started by the launcher before retrying.

## Linux

Complete [setup](README.md#setup) and the [local fixture workflow](README.md#local-fixture-workflow) once. Start the Docker daemon and check that `docker info` works with your account. From the repository root, run the following command.

```sh
./start.sh
```

If an extracted archive lost its executable permissions, use `sh start.sh`. On a desktop the launcher tries GNOME Terminal, Konsole, Xfce Terminal, `x-terminal-emulator` and xterm. Open [http://localhost:5173](http://localhost:5173/) when the web app is ready.

Over SSH or without a supported desktop terminal, install `tmux` before launching. The launcher creates a dedicated session with **API**, **Worker** and **Web** windows. Attach with `tmux -L media-indexer attach`. Use **Ctrl+B**, then **N** to switch windows, or **Ctrl+B**, then **D** to detach. The services listen on loopback. When connecting remotely, forward port 5173 over SSH.

To stop, wait for jobs to finish and press **Ctrl+C** in each service window. [Stop storage separately](#stop-without-deleting-data) from the repository root.

## Manual startup

Open **Docker Desktop** and wait for it to start. Run the following blocks in three separate PowerShell tabs and keep all three open. If a command fails, check the error before continuing.

## Tab 1 — Storage and API

```powershell
Set-Location 'D:\AI-Media-Indexer'
uv run python -m tools.dev storage
uv run alembic upgrade head
uv run uvicorn indexer.api.main:app --no-proxy-headers --host 127.0.0.1 --port 18001 --no-access-log
```

Wait for `Application startup complete`. The API listens on port 18001.

## Tab 2 — Indexing worker

```powershell
Set-Location 'D:\AI-Media-Indexer'
uv run python -m indexer.worker
```

Leave this running so uploads can be indexed. After an indexing update, wait for
active jobs to finish, press **Ctrl+C** in this tab and rerun the worker command.
The new settings apply to future jobs without rebuilding saved indexes.

Longer object detection jobs automatically try the local NVIDIA GPU when it has
enough free memory. To keep object detection on the CPU, run
`$env:INDEXER_OBJECT_CPU = '1'` in this tab before starting the worker.
For automatic selection again, run `Remove-Item Env:INDEXER_OBJECT_CPU` in the
same tab and restart the idle worker. See [indexing measurements](docs/evaluation.md#indexing-speed).

## Tab 3 — Check the API and start the web app

```powershell
Set-Location 'D:\AI-Media-Indexer'
$env:API_URL = 'http://127.0.0.1:18001'
Invoke-RestMethod 'http://127.0.0.1:18001/health/ready'
npm.cmd --prefix apps/web run dev -- --host localhost --port 5173 --strictPort
```

Look for `status` equal to `ready`, then open **[http://localhost:5173](http://localhost:5173/)**.
With `AUTH_MODE=local` in `.env`, the studio opens as the local owner.

## Index a YouTube video or another hosted recording

1. Open **Ingest media → Video link**. Paste a public video URL you have permission to download and index.
2. Choose the recording’s **Source language** or leave automatic detection on. The downloader looks for matching site subtitles, then original automatic captions. Attaching your own SRT takes priority.
3. Choose **Download video** and keep the tab open. The local API uses yt-dlp to save a copy for review.
4. Check **Caption preview** for the language and up to eight timed lines. Choose **Use these captions** to skip transcription or **Use Whisper** to transcribe the audio locally. When the language is uncertain or different, Whisper is selected by default for recordings with audio. Without usable captions, audio requires local speech recognition.
5. Check the title and selected analyses. If you have reviewed the recording and any subtitles and confirmed they contain no personal data, choose **Approve and index**. Follow the job in **Jobs**.

If you choose Whisper when an SRT is available, open **Caption track** in the player, clip preview or tracking view. Switch between **Whisper**, **Original** and **Both tracks**. Search, corrections and transcript export use the indexed Whisper transcript. The saved original stays read-only.

This works for one recording at a time, up to 2 GiB and 24 hours. Use a public
link that plays without signing in. Playlists and live streams are unsupported.
If **Video link** is missing after an update, restart the API with the last
command in tab 1 and refresh the page. Keep Node.js, FFmpeg and FFprobe on the
API's PATH. The project installs yt-dlp automatically. See [hosted video intake](docs/operations.md#hosted-video-intake).

## Reindex a saved video

1. To enable clip search, [install the clip models](docs/models.md#local-video-clip-embeddings) and set the same `CLIP_MODEL` in the API and worker. Restart both after active jobs finish.
2. On **Dashboard**, choose **Reindex** beside a video, or open it and choose **Search index → Reindex video**. With clip search enabled, **0 clips** means the selected model has no saved clips for that video.
3. Follow the job in **Jobs**. Once it finishes, check the clip count and try **Search → Video clips**.

Reindexing uses the saved media, including downloaded videos. It rebuilds frames,
the enabled clip index and any transcript embeddings. It keeps manual corrections,
works on silent videos and leaves the existing index available until publication.

## Find library videos and resume indexing

On **Ingest media**, choose **View library** to browse all published recordings
you can access. Use **Unfinished imports** for recordings still awaiting
review or their first index. Unreviewed media requires **Review upload**.

On a paused, failed or interrupted stage, choose **Resume** to return it to
the queue and follow progress in **Jobs**. The worker can restart the affected
stage from the saved recording. Completed stages remain available. If a worker
exits unexpectedly, allow up to a minute for its claim to expire. An available
worker can pick up the job automatically.

## Resume an interrupted upload

Keep the same tab open. A dropped request retries four times. Once **Resume upload** appears, click it. After a refresh, choose **Reselect recording**, select the original file and the same SRT if supplied, then choose **Resume upload**. The browser checks each saved part and sends only missing parts. The server keeps the transfer for 24 hours from its start.

If the indicator stays on **Reconnecting**, check the API in tab 3 with `Invoke-RestMethod 'http://127.0.0.1:18001/health/ready'`. If the API is down, run the `uv run uvicorn` line from tab 1. Keep the worker running. Check **Unfinished imports** before starting over if the connection dropped during the final check. For a batch, stay on the queue and run the remaining entries again. Already queued jobs are skipped.

## Search for an action

Use **Search → All media** for a quick search across captions, frames and tracks.
For a visual action, select a recording and switch to **Video clips**. Describe the
action and run the search. The first request can take a minute while the GPU
loads the local models. Open a result to play the four-second interval with
your usual preview context.

Clip search requires the [local clip models and an index for the selected model](docs/models.md#local-video-clip-embeddings).
It ranks overlapping windows and checks up to eight candidates against the full
description. Clips pass when the model favors yes over no. The ranking score
combines the strength of that verdict with the original retrieval rank.
An empty result means none of the checked clips
passed. A brief action can still occur between sampled frames. **Video frames**
provides a denser set of still images for manual review.

## Open a video's artifacts

Open **Dashboard** and click a recording. Use the row below its thumbnail to switch between frames, transcript, faces, voices, masks, scenes, detected objects, screen text, sounds, graph and jobs. Choose **All recordings** in Search to return to library-wide results. See [the recording controls](docs/ui.md#browse-a-single-recording).

## Name and find a voice

1. Open **Search → Voices** and choose a recording. If it has no voice groups yet, use **Faces & voices → Voices → Separate voices** for that recording.
2. Select a group such as **Voice 1** and play a clip. Choose **Name voice**, enter a local alias such as **River** and choose **Save**. The name applies to the whole group without reindexing.
3. Choose **All voices** and type the name. Select the matching recording to hear the clips. Use **Filter clips** to narrow them by [transcript words](docs/ui.md#search-by-voice).

## Follow several faces

Choose **Tracking & masks**, select a recording, pause on someone and choose **Select a face**. Use **Add a face** to pick each additional person. Start playback and use the color switches in the list, or **Box & name** for everyone. [See the controls](docs/ui.md#follow-faces-throughout-a-recording).

If the player says **Using the timeline**, the API is still running an older build. When no upload is in progress, press **Ctrl+C** in tab 1 and rerun only the `uv run uvicorn` command from that tab. The web app and worker can stay open. To apply the corrected sampling interval to future indexing, restart tab 2 separately once **Jobs** shows no active indexing. Restarting does not rewrite existing face groups.

## Restart after a clustering update

1. Check **Jobs** and wait for active indexing to finish.
2. Press **Ctrl+C** in every worker tab and the API tab. Leave Docker and the web app running.
3. For a clustering-only update, rerun the `uv run uvicorn` line in tab 1,
   wait for startup, then start one worker in tab 2.
4. Refresh the studio. Under **Settings**, check **Automatic face grouping**.
   With `FACE_GROUPING=query-decompose` in `.env`, expect **ArcFace + HDBSCAN · EdgeFace + SFace**
   and **SCRFD 10G** for face tracking. If you see SFace instead, check
   [the model setup and local verification command](docs/models.md#query-decompose-face-grouping).
   The default `hybrid` mode uses **SFace + DBSCAN + EdgeFace Base** when installed.
5. In **Faces & voices**, choose a recording, open **Faces** and click
   **Cluster Faces**. The result shows how many tracks were compared, how many
   groups the first pass found, and how many tracks were grouped or separated.
   Choose **Cluster Voices** in **Voices** to regroup speakers. For individual corrections open **Clip details** or **Manage clusters**.

To verify the optional query-decompose models without opening a recording, use a
PowerShell tab in the repository root. The first command checks both weights and
runs local inference. The second prints the model selection the API will use on startup.

```powershell
.local/people/Scripts/python.exe -m tools.check_query_faces
uv run python -c "from indexer.media.grouping import face_method; print(face_method())"
```

**Grouped** shows one card per group of two or more face tracks. **Single tracks**
shows appearances the app has kept separate. **All tracks** counts every
appearance, so the same person can contribute many tracks. None of these counts
establishes the number of people in a recording.

Grouping preserves manual edits and uses existing detections. **Run again**
replaces that analysis, including its names and edits. To fix split groups, use
**Cluster Faces** first. This rechecks lighting and side views on existing tracks.
For a named or manually edited group, open **Suggest face groups** to review
possible additions. Use **Add clips** to attach missed appearances yourself.
If a face never appeared in the index, only a fresh face detection pass can
find it. Test on a new recording before replacing an
edited analysis. See [detection and grouping checks](docs/models.md#face-and-speaker-grouping-checks).

If **Faces** reports an older API, click **Recheck API** after restarting.
To verify the running API in a spare PowerShell tab, run the following command.

```powershell
$ready = Invoke-RestMethod 'http://127.0.0.1:18001/health/ready'
$ready.channels | Where-Object { $_ -like 'face*' -or $_ -eq 'edgeface' }
```

The default setup includes `face_dbscan_edge`. An API that reports only
`face` and `face_comparison` still uses the older grouping code.
If clustering returns HTTP 503, check the models below and run this
isolated check with the synthetic avatar. It exercises the same comparison
process that the API and worker use. It leaves your library untouched.

```powershell
Set-Location 'D:\AI-Media-Indexer'
uv run python -m tools.track_models
.local\people\Scripts\python.exe -m tools.check_face_groups
```

New uploads run both passes when you approve face tracking and the models are installed.
For an older installation with an existing people environment, install the grouping
dependency once before starting the API and worker.

```powershell
Set-Location 'D:\AI-Media-Indexer'
uv pip install --python .local/people/Scripts/python.exe scikit-learn==1.8.0
```

The default is `FACE_GROUPING=hybrid`. Set `FACE_GROUPING=main` in `.env` and
restart the API and worker to run only the first pass. To return to two passes,
set it back to `hybrid` and restart both processes.

## Troubleshooting

- **API unavailable** — Open [API readiness](http://127.0.0.1:18001/health/ready).
  If it fails, check tab 1 and run the storage status command below in a spare tab.
  If it returns `ready`, check that tab 3 points to port 18001 and refresh.
- **Jobs stay queued** — Check tab 2 for errors. Start the worker if it stopped.
- **Port already in use** — Check the existing tabs before starting a second copy.
- **Missing models** — Run the check below for speech and search. Add the names of
  [optional models](docs/model-setup.md#choose-models) you installed, such as `check core tracking`.

```powershell
Set-Location 'D:\AI-Media-Indexer'
docker compose --env-file .env -f infra/compose.yaml ps
uv run python -m tools.setup_models check
```

## Docker storage

Start storage with `uv run python -m tools.dev storage` or the launcher. Docker Desktop groups PostgreSQL, Qdrant and SeaweedFS under **ai-media-indexer**. The launcher uses the installed Python S3 client to check the local bucket. Each service rotates three 8 MB local log files.

On upgrades the launcher detects the complete original `media-indexer-fresh` volume set and mounts it through [the legacy volume mapping](infra/compose.legacy.yaml). Keep those volume names. Running a bare Compose `up` with only the base file on an upgraded installation can create empty stores. For manual Compose operations on an upgraded installation use both files in order.

```powershell
docker compose --env-file .env -f infra/compose.yaml -f infra/compose.legacy.yaml ps -a
```

If both volume sets exist, or if a set is incomplete, startup stops. Inspect `docker volume ls` and the mounts on the previous containers. Preserve both sets until you have confirmed the right data and restored any missing volumes. An explicit custom `COMPOSE_PROJECT_NAME` selects an independent stack. Stop any other stack using the same local ports first.

## Stop without deleting data

Wait for active jobs to finish. Press **Ctrl+C** in each service window, then run this from the repository root.

```powershell
docker compose --env-file .env -f infra/compose.yaml stop
```

Keep the Docker volumes, `.env` and `.local` together. They contain your data,
configuration, models and keys.

## First run

Only use this section for a **new checkout**. Install Git, uv, Python 3.12,
Node.js 22.12 or newer, Docker Desktop, FFmpeg and FFprobe. Adjust the path if needed.

```powershell
Set-Location 'D:\AI-Media-Indexer'
uv sync --locked
npm.cmd --prefix apps/web ci
uv run python -m tools.dev init
uv run python -m tools.dev storage
uv run alembic upgrade head
uv run python -m tools.dev seed
uv run python -m tools.make_fixture --out .local/fixtures
```

### Set up local models

The subtitle demo works without weights. For local speech, image search, text search
and reranking on a CUDA 12 Windows machine, review the [model terms and requirements](docs/models.md#windows-setup).
Run these commands from the repository root before starting the API and worker.
Allow about 4.72 GB for weights plus space for the two Python environments.

```powershell
uv run python -m tools.setup_models plan
uv run python -m tools.setup_models install --with-runtime
uv run python -m tools.setup_models check
```

Follow the [model setup guide](docs/model-setup.md) to install individual features,
[import weights offline](docs/model-setup.md#import-weights-offline) or
[switch and restore models](docs/model-setup.md#switch-models).

### Start the studio

Run [start.cmd](start.cmd) or follow [Manual startup](#manual-startup). To try a generated clip, open
**Ingest media**, choose `lantern.mp4` and `lantern.srt` in `.local\fixtures`,
select **Start upload**, then **Approve and index**. Follow progress in **Jobs**.
