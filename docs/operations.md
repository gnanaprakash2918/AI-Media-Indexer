# Operator guide

Use the isolated fixture instructions in [README](../README.md). Never expose the development ports. Ports 5432, 6333 and 9000 are loopback-only PostgreSQL, Qdrant and SeaweedFS S3. The default fixture uses local disk for media. Keep .env, .local and the Compose volumes private and together. An empty installation needs a fresh Compose project and unused ports. Do not reuse an existing project's database with newly generated credentials.

## Upgrading an existing fixture

Stop the API and workers, keep the current object store and database together, and follow the backup procedure before upgrading. With the existing fixture services running, use `uv run alembic upgrade head` and `uv run alembic check`. Revision 020 adds pending object cleanup and upload approval receipts. Restart the API and workers together. A downgrade that drops those tables loses pending cleanup and retry history.

The worker collects expired upload parts and abandoned previews with recorded keys. This cannot discover files that older workers left without a database reference. Newly generated previews preserve delayed audio. Existing previews and visual indexes are unchanged. Check the first scene cut against playback before relying on older results from recordings with delayed streams.

Revision 021 adds a PostgreSQL index for finding the latest job events by tenant, library and resource. Allow disk space for the index and keep writers stopped during its construction. Downgrading from 021 to 020 removes only this index.

## Database connection capacity

Each serving API event loop keeps up to five idle PostgreSQL connections and can open ten more during bursts. Budget up to 15 per loop plus room for workers, tools and independent access checks. Event streams return their connection between polls. Shutting down the API closes its pool. The catalog sends all authorized metadata even when only one page is visible, so measure response sizes and database query plans with representative libraries before increasing concurrency.

The catalog and the Jobs list and detail endpoints return their connection and release the library lock before sending the response. Slow clients can still consume bandwidth and API memory. Event streams and write transactions have separate lifetimes.

Each worker process shares a bounded pool for job claims. Budget one connection for its primary lane plus one per CPU lane (`INDEXER_CPU_WORKERS`, default 2, range 1–3). This pool permits no overflow and closes on shutdown. Lease renewals, processing, cleanup and publishing use additional independent connections. Count those when setting the database connection limit.

## Hosted video intake

With local storage and the loopback owner, `GET /capabilities` returns
`link_import` for importers. Send a library-scoped `POST /uploads/link` with
`X-CSRF`, a fresh `Idempotency-Key` and a JSON body containing `url`, optional
`language` and optional `subtitle` (UTF-8 SRT text up to 4 MiB). Retry a lost
reply with the same key and body. Success returns a restricted recording.
The response includes `subtitle_source` (`uploaded`, `host`, `automatic` or
`null`) and `subtitle_language`. A supplied SRT takes priority. Otherwise
yt-dlp tries published subtitles and then original automatic captions in
the requested language. A generic language such as `ta` also accepts `ta-IN`.
With `language=und`, the API uses the selected audio or recording language,
then an unambiguous original track or the sole available caption language.
It skips machine translations marked by YouTube. Direct SRT and WebVTT
tracks up to 4 MiB are normalized to UTF-8 SRT and checked against the saved
video duration. If no track matches, the API keeps one available alternative
and defaults to Whisper for recordings with audio.

The local uploader can preview up to eight cues (350 characters each) through
`GET /videos/{video_id}/source-captions` before review. Set `use_whisper` on
the review request to override the default. Choosing Whisper preserves the
original SRT as an alternate track and indexes the speech transcript. Only
the selected track is searched and editable. After publication the same
endpoint returns the saved alternate for comparison, subject to current
playback and search access. Silent recordings need no transcription.

Use the normal review action to start indexing. Only import material you
are authorized to download and process.

Run `uv sync --locked` and keep FFmpeg, FFprobe and Node 24 on the API's PATH.
The locked [yt-dlp package](https://github.com/yt-dlp/yt-dlp#dependencies)
includes the YouTube JavaScript components. The API contacts the host and
its media servers. It sends the URL to a temporary child over stdin and
discards extractor diagnostics. Browser cookies and custom yt-dlp plugins
are disabled. Only public HTTP(S) connections on ports 80 and 443 are
allowed. Keep the development services bound to loopback.

Each API process handles one download at a time. The download timeout is
30 minutes. The combined streams and the remuxed video are each limited to
2 GiB. Allow space for both during import. A single recording can run up to
24 hours. Playlists, live streams and protected media are unsupported.
The download runs while the request is open. After an interruption check
unfinished imports before retrying. An incomplete download starts over.

## Optional identity provider

The local workspace still opens as its single loopback owner. A separate deployment using `AUTH_MODE=oidc` needs `OIDC_ISSUER` (the exact HTTPS issuer), `OIDC_METADATA`, `OIDC_CALLBACK`, `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET` and a private `SESSION_SECRET`. Use separate credentials, database and origin for each environment. Register the HTTPS callback ending in `/api/v1/auth/callback`. The broker must support the authorization code flow with [PKCE S256](https://datatracker.ietf.org/doc/html/rfc9700#section-2.1.1). Only pre-provisioned `issuer|subject` principals with active library memberships can access data. Local fixture principals cannot cross into this mode.

Discovery and callback denials are covered by isolated tests. A customer identity provider, full lifecycle provisioning, row-level security and end-to-end revocation drills still need qualification.

## Verification

Run the two locked installs, Chromium installation, initialization, Compose, migrations, seed and fixture generation in README. Repeat the upgrade and then run these commands. Browser commands start and stop their own processes. Run them one at a time. Each full pass creates additional synthetic video revisions. The GPU checks have separate prerequisites in [models](models.md).

```sh
uv run alembic upgrade head
uv run ruff check --no-cache .
uv run ruff format --check .
uv run mypy src/indexer
uv run python -m tools.openapi
npm --prefix apps/web run schema
git diff --exit-code -- apps/web/openapi.json apps/web/src/api/generated.ts
uv run pytest -q
uv run python -m tools.wheel
npm --prefix apps/web run typecheck
npm --prefix apps/web test
npm --prefix apps/web run build
npm --prefix apps/web run e2e
uv run python -m tools.verify --through P39
uv run python -m tools.verify --through P39 --profile live
```

The live command exits unsuccessfully at the first unmet acceptance condition. Its result and the local suite are recorded separately under .local/checks. For a single focused browser phase after P07, first ensure the generated recording has been committed once.

## Recovery

Freeze intake, stop the worker and use a new empty backup destination. These commands cover the development PostgreSQL database only. Both commands check that the database URL points to the loopback port published by the development Compose project. Use the same fixture configuration for both steps. The dump uses the database selected by `DATABASE_URL`, including when an isolated test database has its own name.

```sh
uv run python -m tools.backup --out .local/backups/check-001
uv run python -m tools.restore --backup .local/backups/check-001
```

Restore creates a different database, copies current denial rows, checks epochs, discards sessions, pauses running jobs and leaves the gateway closed. For each full denial it schedules any missing local projection cleanup. Repeat replay preserves progress and receipts. A conflicting denial rolls back the attempt. Check the pending tasks and confirm the projection inventory before opening access. Preserve the current policy ledger separately. Neither command backs up or rebuilds object storage or vectors. Keep all restored data offline pending validation of source digests, withdrawal, projection generations and playback. See [incident procedures](runbooks/incidents.md). Never point the running gateway at the restored database as an automatic recovery step.

## User controls

In **Search**, choose **All matching transcript cues** from **All media** or **Transcript** to evaluate every matching cue before returning the top page. The full scan covers transcripts only. **Fast** ranks a shortlist and restores the scope you started from. If a transcript has been replaced while you are editing, copy your draft and reload the recording to find the current cue. A correction to a current cue prevents automatic retranscription.

Select Studio as reviewer. Import the generated MP4 and its SRT. Approval is restricted to this pair. Jobs shows indexing progress. Search terms together, use double quotes for a case-sensitive phrase or ask when the subtitles mention a quoted phrase. Expand **Why this matched**. A cue start cannot confirm speech or a person's identity. Open the cited moment, check the actual frame and surrounding cues, then correct the subtitle only if warranted. Save and undo are revision checked. Reload before retrying a conflict. **Back to search** checks access and restores your place in the results. After a correction, it runs the search again to reflect the edit.

Tab moves focus. Enter submits a search, Shift+Enter inserts a line break, and native controls support keyboard playback. Outside text, selection and video controls, comma and period step to adjacent presented frames. Use the cue bar or transcript to seek. Type an elapsed time such as `00:00:04.000` to jump. Refinement measures a blue change only on the synthetic fixture. Similarity scores are uncalibrated. Always inspect the media.

Privacy shows the withdrawal action only with an eligible binding. Seed accounts have none. For exclusion, stop processing and contact the responsible library operator with the library and affected interval. Keep it restricted until resolved. Use [Tracking & masks](ui.md#track-an-object-and-inspect-its-mask) to revise a prompt as a new preview. Diarization edits, face corrections, personal search and protective exports are unavailable. No remote model calls or media uploads to third parties occur in this fixture. Dependency and model setup contact public distribution services. Keep any sensitive material outside this candidate.


### Withdrawal processing

The fixture worker checks pending projection tasks on its cleanup pass. For a full denial it removes local SQL publication membership, postings, caption vectors, frame batches and projection records for directly reviewed participant revisions and registered revision, partition or projection dependencies. Each transaction removes at most 256 rows. The cursor counts confirmed removals. A final empty scan records one receipt. The privacy page reports this local result after refresh. Keep access closed while other destinations are reconciled. Original files, external indexes, backups, transitive links and interval-level decisions still require separate qualification.
