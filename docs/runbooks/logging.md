# Local diagnostics

Use the same environment for the API and indexing worker. The usual startup commands in the [README](../../README.md) enable INFO by default. The API and worker read these options from PowerShell or the repository `.env` at startup. A shell variable overrides the file. The Vite development proxy reads the shell variables.

| Option | Values | Default |
| --- | --- | --- |
| `INDEXER_LOG_LEVEL` | DEBUG, INFO, WARNING, ERROR, CRITICAL | INFO |
| `INDEXER_LOG_FORMAT` | auto, console, json | auto |
| `INDEXER_LOG_COLOR` | auto, always, never | auto |
| `INDEXER_LOG_DIR` | Optional directory for API and worker JSON lines | Disabled |

An interactive terminal gets color with readable field names. Redirection gets JSON lines. Set `NO_COLOR` for plain output. Setting color to `always` requests the console format even through a pipe. Explicit JSON format always excludes ANSI escapes. Times use UTC and durations use milliseconds.

To see detailed progress, set these in each PowerShell terminal before starting the service.

```powershell
$env:INDEXER_LOG_LEVEL = "DEBUG"
$env:INDEXER_LOG_COLOR = "always"
$env:INDEXER_LOG_DIR = ".local/logs"
```

The release gateway emits JSON with the response status, elapsed seconds, response size and upstream request ID when available. It groups requests as web, health or API traffic. The candidate Compose stack rotates each service’s local container logs at 8 MiB with four files retained.

The optional files use `api-<pid>.jsonl` and `worker-<pid>.jsonl` with three 8 MiB backups per process. A restart creates a new pair. Limit access and manage old process files according to local retention rules. If the directory cannot be opened or file rotation fails, the service reports `service.log_unavailable` once and keeps writing to the terminal. Correct disk space or permissions and restart the affected process to enable file output again. Do not enable Uvicorn access logging, SQL echo or HTTP wire dumps. Third-party debug output can include private URLs, SQL parameters or credentials.

## Follow a search or ingest

1. In **Settings → Workspace → Browser log level**, choose DEBUG. Open the browser console and enable verbose messages. This preference affects just the browser. It stores the level locally and sends no logs to a remote collector.
2. Find `request.end` or `request.failed`. Copy the `request_id` field. It also appears in the `X-Request-ID` response header. Match it to the API log. The server assigns a fresh ID, even on rejected requests.
3. For an upload, find `upload.approved` and follow its `job_id`. Each claim has its own `attempt_id`. Match `parent_job_id` and `parent_attempt_id` on queued child analyses. Each child gets its own attempt ID at claim. Check the measured count and unit, then `job.receipt` and `job.committed`. A stage announcement alone does not prove that a transaction committed.
4. For retrieval, open `search.fused`. The `frames` field counts scanned frame vectors and `unindexed` counts permitted videos missing frame vectors when visual retrieval ran. The `hits` field counts returned moments by evidence channel. A moment with both a frame and a sound counts once in each. Check `gaps` for unavailable evidence, `search.reranked` for the neural count and changed positions, and `agent.complete` for the answer state. DEBUG distinguishes skipped English reranking from a failed provider. A score cannot establish speaker identity.
5. Check elapsed time and database totals on `http.complete` or `job.committed`. A slow database operation raises a warning at 500 ms. Mask completion reports measured frames and whether tracking reached the end, a cut, a gap, a limit or a lost subject.

To follow a single process in PowerShell, select the latest log in the optional directory.

```powershell
$log = Get-ChildItem .local/logs -Filter "worker-*.jsonl" |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath $log.FullName -Tail 20 -Wait
```

## Troubleshoot face and voice suggestions

If the UI reports an older API after an update, restart the API with the [local startup command](../../README.md#setup) and refresh the page. Restart the worker between indexing jobs for new automatic grouping code. The browser hot reloads independently of Python. You can check the API version without opening a recording.

```powershell
$schema = Invoke-RestMethod http://127.0.0.1:18001/openapi.json
$schema.paths.PSObject.Properties.Name | Where-Object { $_ -match '/tracks/\{kind\}/(similar|auto-group)$' }
```

Both routes should appear. For the installed comparison weights run `.local/people/Scripts/python.exe -m tools.track_models` from the repository root. Check **Settings → Local models** for SFace, YuNet and the speaker model.

| Suggestion response | What to do |
| --- | --- |
| 409 | Check whether playback is available and reload the recording. |
| 429 | The browser retries after one, two and four seconds. Closing suggestions cancels pending retries. |
| 503 | Verify the [tracking processor installation](../ui.md#optional-model-setup-on-windows). Check the API log for `grouping.unavailable` and `provider.failed`. |
| 504 | Try a five-minute comparison window or a single clip. |

Use **Retry comparison** to repeat the same comparison after recovery. Running the entire analysis again would replace existing groups and names.

## Interpret severity

| Level | Typical events |
| --- | --- |
| DEBUG · cyan | Health checks, polling, storage calls, per-batch inference, heartbeats, cancelled requests |
| INFO · green | Startup, completed requests, search counts, job progress and committed work |
| WARNING · amber | Rejected requests, retries, lost leases, tracking gaps and partial retrieval |
| ERROR · red | Terminal job errors, unavailable dependencies and failed requests |
| CRITICAL · magenta | Worker service failure or an uncaught browser error |

Events use fixed names, bounded numeric measurements, approved operation labels and opaque correlation IDs. The application deliberately excludes query text, transcripts, names, prompts, media, filenames, secrets, raw exception messages, SQL, URLs and stack traces. An error category and a module with a line number identify the failing code when available. Model subprocesses use stdout for machine protocols. Their parent records activity without copying model input, output or stderr.

Use [incident procedures](incidents.md) for containment and recovery. These diagnostics do not replace audit or publication receipts.
