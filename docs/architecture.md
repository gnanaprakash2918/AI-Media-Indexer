# AI Media Indexer architecture

A reviewer can search **“Blue Lantern”**, see the subtitle that matched, and open the recording at **00:00:04.000**. Three decisions make that possible. The API checks who may see the recording. A worker publishes evidence with its time and provenance. The player requests the permitted rendition again when the reviewer follows the citation.

**Local development candidate.** This guide covers generated, reviewed non-personal media. Optional models depend on local installation. The [release boundary](#release-boundary) explains what remains to build and verify for the system in [BUILD.md](../BUILD.md). See the [phase ledger](progress.json) and [receipts](receipts/) for acceptance status.

[System map](#system-map) · [Worked example](#worked-example) · [Access](#access-and-trust) · [Intake](#intake-and-review) · [Jobs](#worker-and-publication) · [Models](#evidence-pipeline) · [Data](#data-model-and-time) · [Search](#retrieval-and-answers) · [Review](#playback-and-corrections) · [Privacy](#withdrawal-and-deletion) · [HTTP](#http-inventory) · [Operations](#operations-and-recovery) · [Release](#release-boundary)

## System map

[![Two paths through the studio, API, SQL-backed worker, evidence index and private media store](architecture.svg)](architecture.svg)

Read each row from left to right. Blue follows a write from import to publication. Green follows a query back to the recording. Arrows between stages show the order of work. **PostgreSQL connects the API and worker.** The browser never needs storage credentials and the API can accept work while the worker is offline.

### Processes and boundaries

The [UI motion diagram](motion.md) traces the browser side of this map. It separates library totals, search type selection and progress events, and explains what stays visible with reduced motion.

The application is a modular monolith. Two Python processes import the same `indexer` package. A separate web application speaks HTTP to FastAPI. Local model processes run on demand so an ordinary subtitle lookup can run without loading a model. The [product decision](adr/0001-product-contract.md) explains the scope of the single-owner workspace.

```mermaid
flowchart LR
    browser["Studio · 5173"]
    api["FastAPI · 18001"]
    worker["Worker"]
    database[("PostgreSQL · 5432")]
    media[("Private media · disk or S3")]
    providers["Local models"]
    vector["Qdrant · 6333"]
    host["Public video host"]
    broker["OIDC issuer"]
    browser <-->|"HTTP and events"| api
    api <-->|"policy, queries, jobs"| database
    database <-->|"leases and results"| worker
    api <-->|"uploads and ranges"| media
    media <-->|"media and previews"| worker
    api -.->|"verify and rank"| providers
    worker -.->|"analysis"| providers
    api -->|"readiness"| vector
    api -.->|"explicit link import"| host
    api -.->|"deployment only"| broker
```

Solid lines show normal process dependencies. Dashed lines require a feature or a different authentication mode. The model processes belong to their callers. The diagram groups them by function.

| Boundary | Responsibility | Implementation |
| --- | --- | --- |
| Browser | Route by library, manage session state, transfer parts, render jobs and evidence, request playback | [App](../apps/web/src/app/App.tsx), [Workspace](../apps/web/src/app/Workspace.tsx), [HTTP client](../apps/web/src/api/client.ts) |
| API | Resolve actor and library, validate inputs, enforce policy, run retrieval, authorize bytes and handle edits | [Composition root](../src/indexer/api/main.py), [dependencies](../src/indexer/api/deps.py), [routes](../src/indexer/api/routes/) |
| Worker | Claim jobs, renew leases, stage media and features, publish atomically in SQL and report outcomes | [Dispatcher](../src/indexer/worker/__main__.py), [scheduler](../src/indexer/worker/scheduler.py), [stages](../src/indexer/worker/stages/) |
| SQL | Canonical catalog, policy, lease state, evidence, local vectors, edits and outbox | [SQLAlchemy tables](../src/indexer/db/tables.py), [Alembic migrations](../migrations/versions/) |
| Private objects | Keep upload parts, source bytes, sidecars, renditions and masks behind server-owned keys | [Local and S3 adapters](../src/indexer/storage/), [Compose stores](../infra/compose.yaml) |
| Models | Check installed capabilities, invoke the selected processor and validate outputs | [Providers](../src/indexer/providers/), [profiles](../profiles/), [model setup](models.md) |

**Where vectors live.** Local similarity search reads PostgreSQL binary columns and scores them in bounded NumPy batches. Qdrant participates in readiness and storage compatibility checks. An external vector projection with independently acknowledged writes and a generation switch remains release work. The same distinction applies to the graph. The current explorer assembles scoped evidence from SQL.

## Worked example

The [fixture generator](../tools/make_fixture.py) creates a silent 14-second MP4 at 25 fps and one SRT cue. The image changes from black to blue at four seconds. The words “Blue Lantern” come from the sidecar. A subtitle match proves what the sidecar says. It cannot establish that anyone spoke those words or that a lantern appeared.

```mermaid
sequenceDiagram
    participant UI as Studio
    participant API as FastAPI
    participant DB as PostgreSQL
    participant Files as Private files
    participant W as Worker
    UI->>API: Upload MP4 and SRT
    API->>Files: Stage, validate and assemble objects
    API->>DB: Register revision
    API-->>UI: Restricted recording
    UI->>API: Approve recording
    API->>DB: Review and enqueue
    API-->>UI: 202 and job ID
    W->>DB: Claim with token and expiry
    W->>Files: Verify inputs, write MP4
    W->>DB: Publish evidence and receipt
    UI->>API: Search quoted phrase
    API->>DB: Authorize and read cue
    API-->>UI: Citation at 4000 ms
    UI->>API: Resolve playback asset
    API->>DB: Check playback review
    API-->>UI: Asset ID
    UI->>API: Request byte range
    API->>DB: Recheck permission
    API->>Files: Read versioned range
    API-->>UI: 206 Partial Content
    UI->>UI: Seek to 4.000 seconds and pause
```

After [local setup](../README.md#local-fixture-workflow), upload `lantern.mp4` with `lantern.srt`, approve it and wait for the core job to commit. The following body isolates the lexical path on the library's `POST /search` route.

```json
{
  "query": "\"Blue Lantern\"",
  "filters": { "channels": ["subtitle"] },
  "limit": 1
}
```

| Checkpoint | Expected observation |
| --- | --- |
| Completion | The source is restricted. A successful transfer confers no search or playback rights. |
| Review | The service records full-duration purposes. The job is ready, while its evidence is still unpublished. |
| Publication | The active generation references a subtitle partition. One cue has the half-open span `[4000, 5300)` ms. |
| Search | The hit and citation identify the same video, revision and observation. The method is `srt-1` and the verification state is `supplied_text`. |
| Playback | The clip preview plays the result. **Open recording** pauses at four seconds. A sample at 5300 ms falls outside the cue. |

To follow a result across requests, match `items[0].citation_ids[0]` to `citations[0].id`. The citation's `generation_id` should equal `snapshot` and its `revision_id` should match the playback response for this recording. Here are the stable fields from the expected citation, omitting run-specific IDs.

```json
{
  "channel": "subtitle",
  "method": "srt-1",
  "span": { "start_ms": 4000, "end_ms": 5300 },
  "uncertainty_ms": { "start": [0, 0], "end": [0, 0] },
  "verification_state": "supplied_text"
}
```

Try a second lookup with the quoted phrase `"blue lantern"` on the same fixture. The case-sensitive search should return no literal hit. Removing the quotes enables the term path. If the library contains other imports, restrict `filters.video_ids` to the recording under review.

See the [server test](../tests/test_p07_subtitles.py) and [browser test](../apps/web/e2e/p07.spec.ts) for the executable journey. The [separate benchmark](indexing-benchmark.svg) used a 75-second synthetic recording with six analyses. Its timing does not describe this fixture or predict production capacity.

## Access and trust

### Identity and scope

1. The studio reads `/api/v1/auth/config` and tries the existing session. Local mode can open the single loopback owner automatically. The fixture login for role tests is hidden from OpenAPI. Both modes require the fixture profile and a loopback client.
2. In OIDC mode, the [session adapter](../src/indexer/api/routes/session.py) uses Authlib, HTTPS endpoints and S256 PKCE. A pre-provisioned issuer and subject identify the principal. Login commits the server session before sending the cookie or redirect. A live broker and lifecycle provisioning remain unqualified.
3. The `indexer` cookie carries a session ID. It is HTTP-only, SameSite Lax, secure in OIDC mode and expires after two hours. Authenticated writes require the session's `X-CSRF` header. A library ID selects an active membership. The server supplies the tenant, role and epoch.
4. The browser keys its history by principal, expiry, library, epoch, role and actions. It rechecks access on navigation and restoration. The server independently checks each request. A saved link, cached hit or visible button grants no authority.

| Membership | Actions assigned in the API | Consequence |
| --- | --- | --- |
| Viewer | `read` | Can request permitted evidence and playback. |
| Reviewer | `read`, `review`, `import`, `edit` | Can import, review and correct within current permissions. |
| Operator | `import`, `operate` | Can manage intake and jobs without a general evidence read. |
| Administrator | `admin` | Has no implicit review, playback or personal ownership right. |

### Resource decisions

The [scope helpers](../src/indexer/api/deps.py) constrain tenant and library. Video-scoped reads select the newest revision first, so a newly restricted revision hides older hits. [The policy decision](../src/indexer/policy/decide.py) requires a current library epoch and full-duration non-personal reviews for each requested purpose. It also checks the active generation when supplied. Partial or ambiguous reviews fail this path.

[Track permissions](../src/indexer/policy/tracks.py) additionally require the local fixture, local storage, process/search/playback reviews and the requested analysis approval. A library denial closes this local track path. Personal ownership is a separate decision involving a verified, unexpired binding, a current purpose grant and absence of a relevant denial. Personal search and diaries remain outside the candidate.

Treat URLs, filenames, subtitles, OCR, prompts, model responses and query strings as untrusted data. The API sanitizes validation errors. The model cannot confer a permission or add an uncited source. External network activity is described under [operations](#operations-and-recovery).

## Intake and review

Two entry paths converge on a restricted source and an immutable revision. A source names the recording. Its revision identifies the exact stored bytes by object key, version, size and digest.

### Resumable files

1. [The browser](../apps/web/src/features/ingest/transfer.ts) starts an upload and retains its ID. [The API](../src/indexer/api/routes/uploads.py) scopes it to the principal and library. Part size is the smaller of 4 MiB and the configured in-flight byte limit. The request schema accepts sizes through 1 TiB. Actual processing capacity is much smaller and depends on the media.
2. Each zero-based part carries an exact `Content-Range` and a hex SHA-256 `Digest`. The server checks length and digest, stages the bytes and records the part. Repeating the same part is safe. Conflicting content returns 409. After interruption, inspect the server's received ordinals and digests before resuming.
3. If the media has a separate subtitle file, complete that upload first. The API accepts one UTF-8 SRT sidecar up to 4 MiB. Media completion checks the ordered digest list, total bytes, sidecar ownership and binding. The server assembles the objects and registers the revision. Abandoning an open upload does not delete a registered source.

### Hosted video

[Link intake](../src/indexer/api/routes/links.py) is available to local importers using local storage. The API runs a [guarded downloader](../src/indexer/media/hosted.py), validates a public HTTP(S) destination, downloads one recording, remuxes as needed and probes the result. The process admits one download at a time, with a 30-minute timeout and a 2 GiB limit on input streams combined and on the resulting file. An interrupted download restarts. A completed request can be replayed with the same key and body.

A supplied SRT takes priority. Otherwise the [caption selector](../src/indexer/media/hosted_subtitles.py) prefers matching published tracks over automatic captions, normalizes supported SRT or WebVTT and checks duration. It can retain a language mismatch as an alternate. See the [language and network rules](operations.md#hosted-video-intake).

### Approval chooses the first job

Only the local uploader with review authority can preview a restricted sidecar through the source-caption route. That preview returns at most eight cues of 350 characters each. The review action checks the expected review version, restricted state and owner. [Inspection](../src/indexer/media/intake.py) reads versioned bytes, verifies the digest, excludes attached pictures and rejects missing playable streams or durations above 24 hours. The synthetic test path separately checks both fixture digests.

| Selected input | Core stage | Result |
| --- | --- | --- |
| Active SRT | `subtitle` | Validate timed cues against the recording and preserve language and sidecar provenance. |
| Audio with no active SRT | `transcribe` | Require installed local speech recognition. An alternate SRT stays available to the authorized uploader for comparison. |
| No audio and no active SRT | `playback` | Publish a playable video with zero transcript cues. Visual retrieval requires its own encoder. |

The local reviewer can set `use_whisper` to choose speech or attached captions. Only the selected transcript enters search and editing. Review writes the processing, search and playback decisions for the whole recording, adds separately selected analysis purposes, increments the review version and enqueues the job in one transaction. Missing streams can be excluded explicitly with `adapt_to_streams`. Missing requested processors block approval. A 202 acknowledges scheduling.

## Worker and publication

[The worker](../src/indexer/worker/__main__.py) runs one primary lane for core work, rebuilds and masks. One to three analysis lanes handle object, face, voice, sound, OCR and scene jobs. `INDEXER_CPU_WORKERS` defaults to two. This setting controls concurrent lanes. Some analysis children can still use a GPU.

```mermaid
flowchart LR
    ready -->|claim| running
    running -->|fenced commit| committed
    running -->|transient failure| retry_wait
    retry_wait -->|due and claimed| running
    running -->|terminal failure| failed
    failed -->|manual retry| ready
    running -->|pause| paused
    paused -->|resume| ready
    running -->|cancel or withdraw| cancelled
```

### Who can publish

- **Work identity.** The [scheduler](../src/indexer/worker/scheduler.py) hashes tenant, library, revision, epoch, stage, input version and the fixture version tag. A duplicate enqueue resolves to the existing job. A new attempt gets its own ID and increasing token. A job's control revision guards user actions separately.
- **Claim.** PostgreSQL orders eligible rows by priority, ready time and ID. `FOR UPDATE SKIP LOCKED` lets a second worker claim a different row. A claim lasts 60 seconds and renews every 15 seconds. Reclamation marks the old attempt expired. An old token cannot publish.
- **Process.** Work runs outside the claim transaction. The worker checks processing approval before reading and at progress boundaries. [Temporary staging](../src/indexer/worker/staging.py) can spill frame, clip and outline batches to disk. Keep scratch space for the materialized input and preview too.
- **Commit.** Lock the library before the job. Check epoch, job state, owner, token, expiry and processing approval. The publication callback writes the stage output. The same SQL transaction writes the work receipt, closes the attempt and emits progress. A failed check aborts publication.
- **Recover.** Transient failures before token five use randomized backoff. Invalid inputs fail immediately. Pause and cancel clear ownership. Resume can reclaim an interrupted job. [Job actions](../src/indexer/api/routes/jobs.py) compare the expected revision and reject stale buttons. Recovery can rerun a stage. Durable restart at every frame or core boundary is still open.

### What becomes visible together

[Core indexing](../src/indexer/worker/stages/index.py) writes a private playback object before the SQL publication. It then registers the rendition, stream clocks, outline, cues, links, coverage and available vectors. A new generation copies the previous publication membership except for the replaced subtitle partition of this revision. It adds the new partition, sets the source to `published`, advances the library pointer, emits `generation.published` and queues still-approved analyses on initial import.

That transaction determines **visibility**. The file write and SQL commit are separate operations. A crash can leave unreferenced bytes. Do not serve files by guessing a path or assume every staged file was published. Optional tracks commit independently. Frame and embedding rebuilds can replace projections without advancing the subtitle generation. A generation ID alone cannot reproduce every local derivative.

| Failure point | What a reader can observe |
| --- | --- |
| Worker dies after writing the MP4 and before SQL commit | No new public rendition reference or receipt. A replacement attempt can claim the expired job. |
| Worker loses its lease during encoding | The final token and owner check rejects the old attempt. The last committed view remains authoritative. |
| A requested enrichment fails after baseline publication | The new baseline remains visible. Inspect that channel's job and coverage before relying on it. |
| Policy changes during a rebuild | The old epoch cannot pass the publication check. Existing results still require current access. |

### Two event streams

| Stream | Delivery and recovery |
| --- | --- |
| Library `GET /events` | The API polls the SQL outbox, rechecks session, membership, role and epoch, and filters private events. It replays up to 100 visible events using `Last-Event-ID`. An unknown cursor yields `snapshot.required`. Changed access yields `policy.changed` and closes the feed. The [workspace](../apps/web/src/app/Workspace.tsx) refreshes or discards state. |
| Query `POST /search` | With `Accept: text/event-stream`, one request can stream `progress`, up to three permitted caption previews, then `result` or `error`. The client requires a final result. A preview cannot establish a combined match. JSON is also supported. |

## Evidence pipeline

### Core processing

[FFmpeg preparation](../src/indexer/worker/stages/index.py) selects the first playable video and audio streams. Compatible H.264 YUV420p video can be copied. Other video is encoded to H.264. Audio is converted to stereo AAC. The worker strips source metadata and chapters from the fast-start MP4. The source object remains separate.

| Channel | Mechanism | What the index retains |
| --- | --- | --- |
| Timed text | UTF-8 SRT parser or local Whisper large-v3-turbo | Observations with language, provider, provenance and span. Speech timing is estimated. Sidecar endpoints describe the supplied cue. |
| Text similarity | [BGE-M3](../src/indexer/worker/stages/text.py) processes up to 8 texts per batch, taking up to 350 characters per input | A 1024-component normalized vector per cue, space and current edit version. Exact search uses the full projected text. |
| Frame similarity | [SigLIP 2](../src/indexer/worker/stages/vision.py) embeds selected frames in batches of 12 | A 768-component vector per retained timestamp. Identical inputs may share inference while their times remain distinct. |
| Video similarity | [Optional clip encoder](../src/indexer/providers/clips.py) with `CLIP_MODEL=gemma` or `qwen`, disabled by default | Four-second windows at two-second strides, four sampled images per window, 768 components in a separate versioned space. |
| Navigation | [Boundary builder](../src/indexer/media/boundaries.py) uses cuts, feature changes, pauses and time limits | Chapters, events capped at 30 seconds and representative keyframes. These are navigation aids. |

Frame selection scans decoded frames using a 64 × 36 RGB grid. It keeps the first frame of each populated second, prioritizes cuts and adds motion samples with five ordinary slots per second. Novel cuts and abrupt local changes can raise this to twelve, with at most fourteen additional slots in a rolling ten seconds. The decoder may inspect many more frames than the encoder stores. A short event between retained timestamps can be missed.

### Selected analyses and prompts

[Analysis jobs](../src/indexer/worker/stages/tracks.py) read the committed rendition. Each channel requires a suitable input stream and an explicit purpose. The windowed provider path uses five-minute windows and rejects more than 50,000 intervals or 100,000 detections per job. Scene cuts have a separate path. A failed optional channel leaves the core search usable.

| Kind | Local mechanism | Interpretation |
| --- | --- | --- |
| Object | YOLOX-S detections and overlap tracking | Class, interval, sample boxes and scores |
| Screen text | Sampled PP-OCRv4 | Visible strings with sample times and confidence |
| Sound | Zipformer Small audio tagging | Estimated sound intervals, independent of transcript words |
| Scene | RGB frame differences | Candidate hard-cut intervals |
| Face | YuNet with configurable appearance comparison and clustering | Anonymous recording-local groups for review |
| Voice | Pyannote segmentation with ERes2Net or WeSpeaker paths | Estimated turns and recording-local speaker groups |
| Mask | Reviewer prompts [SAM 2.1](../src/indexer/worker/stages/mask.py) with a box and optional points | Preview chunks of at most five seconds and 120 frames. Follow mode checks continuity and stops on cuts, gaps or loss. |

The [model inventory](models.md) covers installation, device settings and provider variants. [Weight revisions](../profiles/weights.json), [clip manifests](../profiles/clip_models.json) and the [answer model](../profiles/rag.json) define separate inputs. The API and worker must agree on retrieval settings and revisions. Similarity, timing overlap and manually assigned labels cannot establish a person's identity or who is speaking.

## Data model and time

The following diagram follows the main relationships used to recover a citation. It omits scope columns and auxiliary tables. The [table definitions](../src/indexer/db/tables.py) and [migrations](../migrations/versions/) define physical constraints.

```mermaid
erDiagram
    LIBRARIES ||--o{ SOURCES : contains
    SOURCES ||--o{ REVISIONS : versions
    REVISIONS ||--o{ RENDITIONS : plays
    REVISIONS ||--o{ STREAMS : describes
    STREAMS ||--o{ CLOCK_MAPS : maps
    REVISIONS ||--o{ TRACKS : groups
    TRACKS ||--o{ FRAGMENTS : spans
    REVISIONS ||--o{ FRAME_BATCHES : encodes
    REVISIONS ||--o{ PARTITIONS : divides
    LIBRARIES ||--o{ GENERATIONS : publishes
    GENERATIONS ||--o{ PUBLICATIONS : includes
    PARTITIONS ||--o{ PUBLICATIONS : joins
    PARTITIONS ||--o{ OBSERVATIONS : contains
    OBSERVATIONS ||--o{ CUE_VECTORS : embeds
    OBSERVATIONS ||--o{ SEGMENT_OBSERVATIONS : supports
    SEGMENTS ||--o{ SEGMENT_OBSERVATIONS : links
```

### Independent versions

| Identifier | Question it answers | What invalidates an old value |
| --- | --- | --- |
| Tenant, library and principal | Whose workspace and request is this? | Logout, session expiry, membership or role change |
| Video ID and source revision | Which recording and exact input bytes? | A newer source revision takes precedence even when restricted |
| Review version | Is this still the intake decision I saw? | A competing review |
| Library policy epoch | May this work or read proceed under current policy? | Withdrawal or another policy invalidation |
| Active generation | Which subtitle partitions are searchable together? | A new base publication switches the pointer |
| Observation ID and edit version | Which wording supplied this result? | Correction or undo creates a new revision |
| Embedding space | Can query and stored vectors be compared? | Different model, processor or sampling signature |
| Job ID, token and control revision | Who can finish or control this attempt? | Reclaim, expiry or a conflicting control action |

Scoped tables carry tenant and library keys. Composite references prevent a child from joining a parent in another scope where those references are defined. Application policy still applies. Tenant-wide database row security is an open gate.

| Migration groups | Responsibility |
| --- | --- |
| 001–003 | Memberships and sessions, reviews and denials, jobs and receipts, uploads and parts, streams, maps and renditions |
| 004–008 | Observations, segments, partition publication, coverage, sampling, speech and projection structures |
| 009–013 | Tracks, fragments, turns, detections, corrections, masks, audiovisual decisions and graph structures |
| 014–017 | Query and live state, saved definitions, rebuilds, exports, audit and purge records |
| 018–019 | Local `frame_batches` for image and clip spaces and `cue_vectors` for versioned text |
| 020 | Pending cleanup of temporary objects and replayable upload approval results |
| 021 | Scoped event index for job progress and latest measurements |
| 022 | Persistent retry counts and due times for object disposal |

A schema can exist ahead of its end-to-end writer and reader. For example, the live and relationship tables do not imply a connected live feed or a verified identity graph.

### The clock contract

[Python](../src/indexer/domain/clock.py) uses rational time. [The browser](../apps/web/src/features/review/clock.ts) uses integer arithmetic for tick conversion. A presentation timestamp (PTS) belongs to one stream, time base and continuity interval.

```text
elapsed_seconds = (pts - origin_pts) × tb_num / tb_den
first_tick_at_or_after(ms) = origin_pts + ceil(ms × tb_den / (1000 × tb_num))
overlap = max(start_a, start_b) < min(end_a, end_b)
```

For a 1/90,000 clock with origin 9,000, the four-second frame begins at tick 369,000. A subtitle on the 1/1,000 annotation clock starts at 4,000. Both mean the same elapsed instant. Compare elapsed times after mapping, never raw ticks from unlike clocks. Intervals are half-open. Keep display padding separate from the measured span.

The current playback response exposes a zero-based map for the full duration. Frame stepping decodes the rendition around the requested time. General variable-frame-rate drift, discontinuities, rotation and exact proxy-to-source correspondence still require qualification. See the [clock fixtures](../tests/gold/clocks.json).

## Retrieval and answers

[SearchPage](../apps/web/src/features/search/SearchPage.tsx) selects the search surface. [The main endpoint](../src/indexer/api/routes/search.py) dispatches recognized measurements, compound requests and track references before ordinary subtitle lookup. The API resolves the current generation and applies scope, purpose and revision filters. Optional comparisons run only against eligible sources.

### Choose the right evidence

| Question or input | Execution path | Meaning of the result |
| --- | --- | --- |
| `"Blue Lantern"` | [Quoted lookup](../src/indexer/search/parse.py) uses a case-sensitive escaped substring of the current cue text | Literal occurrence, bounded by the cue. Separate frame suggestions cannot substantiate the quotation. |
| `blue lantern` | PostgreSQL simple full-text matching or a case-insensitive substring, with optional semantic search | Term hits and independently ranked related moments |
| `show "blue screen" during "Blue Lantern"` | Require a sampled frame inside the matching cue in the same recording | Visual similarity orders the eligible frames. It cannot move a match across the cue boundary. |
| `count transcript "Blue Lantern"` | [Measurement](../src/indexer/api/routes/measure.py) scans eligible published intervals and [merges overlaps](../src/indexer/search/aggregate.py) per recording | Count or duration comes from the scanned intervals. No eligible recordings yields unavailable. A timed-out scan fails. |
| Face or voice label, group or track ID | [Track lookup](../src/indexer/search/track_queries.py) resolves recording-local labels and matching fragments | A local group can recur. Labels reused across recordings do not link people. |
| Spoken topic together with a visible subject | [Compound search](../src/indexer/api/routes/compound.py) intersects cue, voice and face intervals before scoring visual clauses | Joint evidence at a shared time. Attribution to a visible speaker needs separate proof. |
| First one event, then another | [Sequence search](../src/indexer/api/routes/sequence.py) pairs observations on one revision with `0 ≤ second.start − first.end ≤ gap_ms` | Default gap 15 seconds, maximum 60. Up to five non-overlapping pairs per recording and 24 overall. |
| A multi-frame action | [Clip search](../src/indexer/api/routes/clip_search.py) checks window continuity, shortlists up to eight candidates and reranks ordered clips | Local comparison only. A verdict must exceed 0.5. The cutoff still needs independent calibration. |

### How a moment earns its rank

1. [Dense retrieval](../src/indexer/api/routes/similar.py) compares normalized vectors with a dot product within one compatible space. Text reads require a current observation version. Up to 128 missing or stale cues per revision can be encoded during a query. Excess gaps and provider failures are reported.
2. [Moment assembly](../src/indexer/search/moments.py) keeps each cue ID and finds its best in-span frame. OCR can borrow frame evidence only at its exact tick. Other event evidence must cover a shared instant. Unmatched frames can supply independent moments in ten-second buckets. Preview padding never contributes to overlap.
3. [Reciprocal rank fusion](../src/indexer/search/fuse.py) gives one vote per channel, summing `1 / (60 + rank)` with ranks starting at one. For example, ranks 1 and 3 give approximately 0.03227. This value orders candidates. It is not a calibrated probability. A constrained phrase-and-frame query ranks by the visual channel after enforcing the phrase.
4. Evidence tiers prioritize stronger support. When a tier exceeds the page size, the selector retains the winner and considers channel and recording diversity. A [second pass](../src/indexer/search/rerank.py) can rescore supported candidates. Literal text and hard time conditions remain separate from similarity.

Accurate visual search uses the same retrieval channels with or without the reranker. A requested sound can supply its own interval inside a longer caption. On the final authorization pass, [track queries](../src/indexer/search/track_queries.py) also collect up to three examples per channel for the matched frame tick or interval. These face, voice and sound examples describe temporal overlap only. They never add ranking votes for incidental nearby activity.

The [hybrid retrieval comparison](hybrid-retrieval.md) explains how Accurate and clip search use the corrected timeline. Accurate retains the leading Fast frame and allocates later review slots using multimodal ranks, event peaks and keyframe means. Motion checks stay inside known event bounds. The clip endpoint uses event membership to prioritize different windows before verifying the original frame sequences.

Follow `next_cursor` with the same query, filters, mode and page size to continue ranked search, frame search or clip review. Each continuation reruns the permitted query and checks the returned prefix. Restart on HTTP 409. Paged All media includes eligible auxiliary intervals beyond the first 100 per kind. Bounded agent review and model input lengths still limit coverage. Inspect `state`, `coverage.complete_for_indexed_scope`, `missing`, `limited_channels` and unindexed counts where present. The accepted `exhaustive` mode field alone provides no guarantee that every channel was scanned. Zero matches describe the searched evidence only. See [score interpretation and paging costs](search-relevance.md).

### Ask, graph and saved context

- **Ask.** The [agent route](../src/indexer/api/routes/agent.py) chooses a bounded strategy. The general path retrieves up to nine initial candidates. Literal and neighboring-cue requests can return extracts directly. For eligible visual or hybrid questions the optional local verifier inspects evidence, with at most one corrective retrieval. The API releases the database transaction during model work and rechecks the actor, generation and evidence before delivery. It can restart once on a generation change. A textual answer must occur in the selected source text. Results distinguish `grounded`, `matches` and `insufficient`.
- **Graph.** [Evidence selection](../src/indexer/api/routes/review.py) exposes up to 100 permitted cues, 16 fragments per track channel and 16 first-frame entries. [The explorer](../apps/web/src/features/graph/context.ts) builds a bounded navigation view. Time proximity is useful for inspection. It cannot verify a relationship.
- **Saved searches.** [The fixture service](../src/indexer/api/routes/saved.py) encrypts explicit definitions with the private query key and binds them to tenant, library, principal, epoch and saved ID. A rerun reads current evidence. [Feedback](../src/indexer/api/routes/feedback.py) records channel outcomes for the actor without retaining the raw query in the vote.

## Playback and corrections

The [review player](../apps/web/src/features/review/ReviewPage.tsx) uses the citation's video and interval to open the relevant view. A transcript citation carries the observation IDs, source revision, generation, channel, method, timing uncertainty and verification state. Distinguish supplied text, automatic transcription and reviewed edits. A frame match points to a measured sample even when the player shows several seconds of context.

| Interaction | Service behavior |
| --- | --- |
| Open or seek | Resolve the latest rendition with `GET /playback`. The media endpoint checks current permission again and reads the stored object version. Valid single byte ranges return 206, capped at the smaller of 8 MiB and the in-flight budget. Invalid ranges return 416. |
| Inspect time | The [review timeline](../src/indexer/api/routes/timeline.py) pages 15 seconds at a time, up to 200 intervals per channel and 2,000 face samples. Check `more` for truncation. The frame endpoint supports previous, next and at-or-after steps. Refinement currently measures a blue transition on the synthetic fixture. |
| Inspect a track | Review detections, compare group members and adjust recording-local labels. The [overlay](../apps/web/src/features/review/PlayerTracks.tsx) and [mask controls](../apps/web/src/features/review/MaskControls.tsx) aid inspection. They provide no protection against seeing or hearing the underlying media. |
| Reuse a local alias | [Name review](../src/indexer/api/routes/name_matches.py) compares one group with up to 64 unnamed groups of the same kind in other reviewed recordings. The model process decodes separate timelines and returns candidate indices. A reviewer confirms the exact members and versions, with at most one group per recording. The API rechecks access, then commits all source-local edits in one transaction. A conflict rolls back the batch. No persistent identity link is created. |
| Edit a cue | Supply the target, expected epoch, expected revision, quoted `If-Match` value and `Idempotency-Key`. The server appends a correction containing the previous and replacement text, actor and reason. Undo appends another revision. Stale versions return 412 and incompatible key reuse returns 409. |
| Rebuild | [Reindex](../src/indexer/api/routes/recordings.py) can refresh frames or embeddings against the current rendition. Embedding publication verifies its input cue versions. A speech rebuild requires an automatic transcript and refuses to replace a sidecar or manual edits. |
| Change navigation | [Manual boundaries](../src/indexer/api/routes/hierarchy.py) are versioned against the generation and outline. Moving a boundary changes navigation. It does not rewrite the underlying observations. |

**An edit in practice.** A reviewer corrects a cue at version 0. Search, the graph and transcript export use projected version 1. A stored version-0 text vector cannot score the new wording. A bounded query-time encoding or an embedding rebuild can restore semantic coverage. Another reviewer still holding version 0 must reload before submitting. The source file stays unchanged.

### Transcript delivery

The [video insights report](video-insights.md) uses the same one-use export flow. A report preview binds the full displayed snapshot, including current authorized track labels and topic citations. The reviewer can download up to 8 MiB of JSON. Changes to visible observations, the recording revision, permission epoch or active generation invalidate the preview.

The [export service](../src/indexer/api/routes/exports.py) creates a five-minute preview tied to the reviewer, epoch, recording, format and current cue manifest. It limits exports to 10,000 cues and 8 MiB of source text. Download rechecks authorization, expiry and the manifest, then marks the grant delivered and audits the action. A changed transcript requires a fresh preview. Supported text formats are SRT, WebVTT, CSV, JSON and plain text.

The [silent clip editor](../src/indexer/api/routes/regions.py) supports black fill, Gaussian blur and interpolation from the rectangle edges. It limits edits to five seconds of a reviewed, non-personal recording owned by the local reviewer. The rectangle stays fixed. Blur can leave details recognizable and interpolation estimates colors. Neither establishes anonymity. A five-minute, single-use approval covers the exact rendered bytes. Changing the edit, losing access or deleting the source prevents delivery. Previously downloaded files remain outside the service.

Reviewers can edit event times and add caption or OCR notes to a chapter without changing raw evidence. Reviewed names and cross-recording alias confirmation remain subject to track policy. No automatic identity inference, external enrichment, speaker-to-person linkage or camera monitoring is enabled by the clip workflow.

## Withdrawal and deletion

These actions have different authorities, failure modes and evidence of completion.

| | Participant withdrawal | Local recording deletion |
| --- | --- | --- |
| Authority | A current verified binding to the participant. Seed accounts have no such binding. | The local uploader with review rights in the fixture profile using local storage. |
| Transaction | [Withdrawal](../src/indexer/api/routes/privacy.py) locks the library, records a full denial, increments its epoch, withdraws grants, invalidates old policy state, cancels active library jobs and queues projection purge. | [Deletion](../src/indexer/api/routes/recordings.py) checks ownership, locks jobs, removes related catalog rows, queues private object keys and emits a deletion event. Active non-automatic work can require cancellation first. |
| Retry | Repetition returns the existing full denial. An earlier restriction for one purpose cannot suppress a later full withdrawal. | The [local sweeper](../src/indexer/storage/purge.py) attempts file cleanup after commit. A locked file leaves the private outbox entry for a worker retry. |
| Proof boundary | A policy change and a pending purge task prove restriction and scheduling. Cross-store erasure, already delivered bytes, live revocation and backup reconciliation require separate evidence. | Local catalog and file cleanup only. External replicas, backups and participant-wide derivatives require independent checks. |

```mermaid
sequenceDiagram
    participant Owner as Bound participant
    participant API as Policy API
    participant SQL as Library and ledger
    participant W as Worker
    participant UI as Open studio
    Owner->>API: Request withdrawal
    API->>SQL: Verify binding under lock
    alt Full denial already exists
        SQL-->>API: Existing denial
    else First full withdrawal
        API->>SQL: Advance epoch and deny
        API->>SQL: Cancel jobs and queue purge
        API->>SQL: Commit with policy event
    end
    API-->>Owner: Restricted
    W->>SQL: Attempt old job commit
    SQL-->>W: Reject stale epoch or lease
    UI->>API: Read events or request protected content
    API-->>UI: Invalidate old scope or deny request
    Note over API,SQL: Purge still needs proof
```

An epoch change affects the entire library. A previous generation, outstanding export preview or saved definition cannot restore an old permission. If policy cannot be established, keep the affected content closed and preserve the denial ledger during recovery.

## HTTP inventory

Job cancellation keeps its history. Removing a recording through `DELETE /jobs/{job_id}` also removes its other jobs, derived evidence and media. This local-owner operation requires a stopped job, its matching `video_id`, the current job revision as `expected_revision` and explicit `confirm=remove_recording_and_history` in the query. It reuses recording deletion, including checks for active jobs and the object cleanup queue. A stale job revision or ambiguous recording revision blocks deletion. Use the dashboard to review the recording before removing it. There is no background age-based deletion of recordings.

Local reviewers can prune their private evaluation examples with `DELETE /eval-queries?older_than_days=30&confirm=delete_my_older_labels`. This example removes labels older than 30 days in the selected library, including labels hidden by a later withdrawal. It preserves saved searches, aggregate feedback and every other reviewer's labels.

The [OpenAPI snapshot](../apps/web/openapi.json) defines the request models. [Generated TypeScript](../apps/web/src/api/generated.ts) and [the HTTP client](../apps/web/src/api/client.ts) connect them to the UI. Many responses are assembled in route handlers. Consult the handler for field semantics and the associated tests for denial and conflict cases.

Read each operation relative to the scope in the first column. **Root** uses the path as written. **Library** adds `/api/v1/libraries/{library_id}`. **Video** adds `/api/v1/libraries/{library_id}/videos/{video_id}`. The [handoff test](../tests/test_p39_candidate.py) checks the method and path pairs against every operation in the default snapshot.

| Scope | Workflow | Operations |
| --- | --- | --- |
| Root | Process status | `GET /health/live` · `GET /health/ready` |
| Root | Session and memberships | `GET /api/v1/auth/config` · `POST /api/v1/local/session` · `GET /api/v1/session` · `POST /api/v1/session/logout` · `GET /api/v1/libraries` |
| Root | Local owner library management | `POST /api/v1/libraries` · `PATCH /api/v1/libraries/{library_id}` |
| Library | Local model comparison | `GET /councils` · `PUT /councils/mode` · `GET /councils/{council_name}` · `GET /councils/{council_name}/enabled` |
| Library | Manage voters and compare submitted choices | `POST /councils/{council_name}/models` · `PATCH /councils/{council_name}/models/{model_name}` · `POST /councils/{council_name}/vote` |
| Library | Read-only tools and synchronous agent tasks | `POST /mcp` · `GET /.well-known/agent.json` · `POST /a2a/tasks` · `GET /a2a/tasks/{task_id}` |
| Library | Private evaluation examples | `GET /eval-queries` · `POST /eval-queries` · `DELETE /eval-queries/{key}` · `DELETE /eval-queries` |
| Library | Index and job metrics | `GET /metrics/otel` · `GET /system/telemetry` |
| Library | Versioned event review | `PATCH /events/{event_id}` |
| Video | Transcript excerpts and playback previews | `GET /summary` · `GET /sprites.vtt` · `GET /sprites/{sheet_name}` |
| Video | [Recording insights](../src/indexer/api/routes/insights.py) from current captions and permitted track intervals | `GET /insights` |
| Video | Reviewed silent clip edits | `POST /regions` · `POST /regions/{export_id}/download` |
| Library | Dashboard and catalog | `GET /capabilities` · `GET /stats` · `GET /videos` · `GET /intake` |
| Library | Local owner model catalog, installation and selection | `GET /models` · `POST /models` |
| Library | Transfer lifecycle | `POST /uploads` · `GET /uploads/{uid}` · `PUT /uploads/{uid}/parts/{ordinal}` · `POST /uploads/{uid}/complete` · `DELETE /uploads/{uid}` · `POST /uploads/link` |
| Video | Caption choice and lifecycle | `GET /source-captions` · `POST /review` · `POST /reindex` |
| Library | Work and notifications | `GET /jobs` · `GET /jobs/{job_id}` · `POST /jobs/{job_id}/actions` · `GET /events` |
| Library | Explicit removal of a local recording and its history | `DELETE /jobs/{job_id}` |
| Library | Retrieval | `POST /search` · `POST /search/frames` · `POST /search/related` · `POST /search/clips` · `POST /search/sequence` · `POST /agent/query` |
| Library | Saved definitions and relevance | `GET /saved-searches` · `POST /saved-searches` · `DELETE /saved-searches/{key}` · `POST /search/feedback` · `GET /search/feedback/stats` |
| Library | Evidence and media | `GET /graph/evidence` · `GET /tracks/{kind}` · `GET /media/{asset}` · `POST /corrections` |
| Library | Review face or voice matches across recordings and confirm a shared alias | `POST /tracks/{kind}/name-matches` · `POST /tracks/{kind}/confirm-name` |
| Video | Playback and navigation | `GET /playback` · `GET /window` · `GET /timeline` · `GET /frame` · `GET /indexed-frames` · `POST /similar` |
| Video | Outline and face navigation | `GET /hierarchy` · `POST /hierarchy` · `GET /face-anchors` · `GET /face-follow/{detection_id}` |
| Video | Reviewed face or voice names for this recording | `GET /tracks/{kind}/names` |
| Video | Detection and grouping | `POST /tracks/{kind}` · `POST /tracks/{kind}/auto-group` · `POST /tracks/{kind}/clusters` · `POST /tracks/{kind}/labels` |
| Video | Track inspection and changes | `POST /tracks/{kind}/preview` · `POST /tracks/{kind}/samples` · `POST /tracks/{kind}/similar` · `POST /tracks/{kind}/remove` · `POST /tracks/{kind}/remove-member` |
| Video | Prompted masks | `GET /masks` · `POST /masks` · `GET /masks/{track}` · `DELETE /masks/{track}` |
| Video | Transcript and [video insights](video-insights.md) delivery | `POST /exports` · `POST /exports/{export_id}/download` |
| Library | Permissions, audit and removal | `GET /me/permissions` · `POST /withdrawals` · `GET /audit-logs` · `DELETE /videos/{video_id}` |

Mode-specific routes live in [session.py](../src/indexer/api/routes/session.py). The test-only `POST /api/v1/fixture/session` is hidden. OIDC registers `GET /api/v1/auth/login` and `GET /api/v1/auth/callback` only when configured.

### Handling failures

| Response | Client action |
| --- | --- |
| 401, 403, 404 | Refresh session state or report the operation as unavailable. A 404 can conceal an inaccessible resource. |
| 409, 412 | Refresh state, compare the current revision or epoch, and reapply the intended change only after review. |
| 413, 416, 422 | Check size bounds, byte ranges, input syntax and stream compatibility. |
| 429, 503, 504 | Inspect capacity, readiness and the requested provider. For supported retries reuse the same idempotency key and payload. |
| Event-stream error or disconnect | Discard incomplete search previews. Reconnect the library feed or reload a fresh snapshot as appropriate. |

## Operations and recovery

### Runtime profiles

- **Local owner.** Start with [README](../README.md#local-fixture-workflow) and [RUN.md](../RUN.md). [Settings](../src/indexer/db/session.py) default to `PROFILE=fixture`, `AUTH_MODE=local`, `OBJECT_BACKEND=local`. In this mode local retrieval defaults on for installed encoders. The interactive Vite server uses port 5173 and proxies `/api` and `/health` to loopback port 18001. Browser tests reserve 15173 and 18000.
- **Role tests.** The fixture authentication mode uses explicit test actors. Keep the development services on loopback. Store source material, the query key and credentials outside Git. Preserve the existing database and volumes across restarts.
- **Stores.** Development Compose supplies PostgreSQL on 5432, Qdrant on 6333 and an S3-compatible SeaweedFS endpoint on 9000. The default media root is `.local/objects`. Selecting S3 changes object access. Several local features, including hosted import, tracks and clip encoding, require local files.
- **Deployment template.** [Release Compose](../infra/compose.release.yaml) runs a migration before the API and worker, with a [web gateway](../infra/default.conf) on loopback 18080. It expects external services, OIDC, injected secrets and image references. The [profile inspector](../src/indexer/providers/capabilities.py) currently supplies an empty deployment processor map. Base, plus and live profiles requiring those processors cannot pass readiness simply by changing environment variables.

**Data leaving the machine.** Standard fixture inference and retrieval run locally. Explicit hosted import contacts the video host and media or caption servers. Dependency and model setup contact distribution services. A configured deployment also communicates with its identity provider and configured stores. Remote inference is outside this candidate. Never put personal footage, keys, transcripts, private URLs or raw queries in logs or receipts.

### Diagnosing a missing result

| Observation | Check first | Recovery evidence |
| --- | --- | --- |
| API is alive but unavailable | `/health/live` checks the process. `/health/ready` checks SQL, the selected media root or bucket, Qdrant and the processing profile. | Restore the failing dependency and check required and optional channels separately. |
| Upload finished but no search hit | Inspect intake state, review version, current epoch, job and latest attempt. | A committed receipt and the correct publication pointer for the reviewed revision. |
| Text works but images or clips are absent | Inspect stream presence, enabled providers, space revision, indexed counts and missing-channel flags. | A permitted rebuild with compatible vectors and observed frame or clip counts. |
| Worker stopped mid-job | Inspect lease expiry, token and control revision. Preserve current objects and prior evidence. | A new valid attempt commits once. The stale attempt cannot publish. |
| Search hit no longer plays | Resolve current membership, revision, playback review, rendition version and range. | Fresh authorized playback or a safe denial. Never substitute original bytes. |
| Access or deletion is uncertain | Freeze affected reads and publication. Check invalidations, private cleanup and sink-specific purge receipts separately. | Keep access closed until the latest denials, objects and projections reconcile. |

Use the [logging runbook](runbooks/logging.md) to follow `X-Request-ID`, `job_id`, `attempt_id`, generation and stage counters. Compare `job.receipt` with `job.committed` and review `search.fused` gaps. The [incident runbook](runbooks/incidents.md) assigns recovery checks by subsystem.

### Capacity and recovery

A rough payload budget is `sample count × dimensions × 4 bytes` for the current float32 vectors. At one sample per second an hour of 768-component frames needs about 10.55 MiB. At five per second it needs 52.73 MiB. Each 1024-component cue adds 4096 bytes. Add clip vectors, SQL rows and indexes, original files, renditions, masks, scratch space, replicas and backups separately. These are arithmetic estimates. Measure actual bytes and peaks before admitting a workload.

Follow the [backup and restore procedure](operations.md#recovery) with intake frozen and the worker stopped. The local tools cover PostgreSQL. Restore into a separate database with the gateway closed, reconcile current denials and epochs, discard sessions and review paused jobs. Recover objects, keys and external projections separately. Validate source digests, known citations, withheld intervals and direct playback denials before reopening. Roll back to compatible code and a validated generation while retaining current policy and stored data.

## Architecture audit

Keep the modular monolith and separate worker. The largest measured waits came from repeated database calls and mounting previews for the entire catalog. Both improved within the existing deployment. See the [local measurements](evaluation.md#search-job-history-and-connection-use) for the workloads and limits.

### Where responsibilities belong

| Principle | Finding and decision |
| --- | --- |
| Single responsibility | HTTP handlers parse requests and check access. Search and worker code share [scope predicates](../src/indexer/db/scope.py) and [cue logic](../src/indexer/search/cues.py). Search handlers reuse [source selection](../src/indexer/search/sources.py). Large tracking, import and search components still combine editing, fetching and rendering. Extract each independent interaction with its behavior tests. |
| Extension and substitution | The provider adapters separate model calls from search. Before adding a provider, run the same dimension, empty input, timeout and failure checks on each implementation. Keep model spaces distinct even when their vector sizes agree. |
| Interface segregation | Keep the catalog read path independent of edits and event streaming. As client components shrink, give each one only the data and callbacks needed for its interaction. |
| Dependency inversion | The worker accepts a database for claims. Lower layers have no static imports from the HTTP layer. A [release test](../tests/test_p39_candidate.py) checks that rule. Keep policy checks shared across every caller. |
| DRY | Route-to-route Python imports fell from 60 distinct directed pairs at `63c02b2` to 33. Two cycles remain, one across search handlers and another between tracks and automatic grouping. Move shared queries into the search package as those paths change. |
| KISS | The [recording shelf](../apps/web/src/features/library/RecordingShelf.tsx) renders nearby cards. The picker still receives the full list. Measure payloads before adding server-side filtering. The grouping editor, mapping browser and track groups still import one another. |
| Interface design | The [generated contract](../apps/web/openapi.json) has 67 of 100 operations with an empty JSON success schema. Run `uv run pytest -q tests/test_p39_candidate.py -k architecture_http_inventory` to recheck the counts. Add typed responses first for the catalog, jobs and search. Verify field filtering for each role before removing client-side checks. |

This SOLID review covers the boundaries above. Import counts include function-local imports and measure coupling. Execution frequency requires runtime profiling.

### Next performance checks

1. **Corrected transcripts.** A 40,000-row fixture required 79,999 correction probes. Test indexed effective text against edits, reversals, Unicode substrings and withdrawal before changing matching behavior.
2. **Publication.** New generations copy membership rows while holding the library lock. Measure rows written and lock duration during successive imports. Verify crash recovery and current denials before shortening the transaction.
3. **Ranking.** Scoring 40,000 synthetic candidates used 45.6 MB of additional traced allocations for 12 results. Compare bounded ranking against the exact order across ties and rare-language queries.
4. **Remote media.** Three simulated opens of a 32 MiB rendition read 96 MiB. Measure range reads, scratch usage, cancellation and denial during playback before enabling large remote workloads.

## Release boundary

[Progress](progress.json) records P00–P02 as verified. P03 is the first open dependency. Passing tests for later components are useful local evidence. Full release remains blocked.

| Phase range | Local evidence | What still gates the target architecture |
| --- | --- | --- |
| P00–P07 · foundation | Clock arithmetic, storage, access checks, job leases and the synthetic phrase-to-playback journey | Live identity, provisioning, row security, interval consent, grant expiry, complete withdrawal and wider integration |
| P08–P15 · indexing | Bounded sampling and decode helpers, local speech, vectors, OCR, navigation and publication | Long-file restart, drift, seam ownership, truthful per-channel coverage, real model qualification and cross-store publication |
| P16–P23 · context and search | Track and mask previews, evidence browsing, bounded retrieval, corrective Ask and replay helpers | Speaker attribution, reviewed multilingual relationships, hard predicates across channels, large-catalog audit and live connectors |
| P24–P33 · studio | Intake, job recovery, search, review, group edits, cue correction and text export | Accessibility, large libraries, long timelines, general correction history, private diaries, redaction, administrative and purge workflows |
| P34–P39 · qualification | Synthetic evaluation, resource checks, logs, database recovery tools and candidate packaging | Locked human labels, failure drills, signed images, complete restore, real 120-hour and live rehearsal, independent operator and rollback approval |

### Extension points

1. **Long recordings.** [Core windows](../src/indexer/media/windows.py) and [profile budgets](../profiles/base.yaml) describe 600-second owned spans with five seconds of context. The release path needs durable per-core receipts, explicit channel watermarks and seam reconciliation. The local worker can still materialize a full recording and limits local intake to one day.
2. **External projection.** Derive versioned points from approved evidence through idempotent consumers. Reconcile membership, model space, IDs and counts before switching generations. Keep the last compatible pointer until validation. Recheck the latest denials even for a pinned read.
3. **Live delivery.** [Replay](../src/indexer/media/live.py) exercises paced files, continuity and sequence deduplication, a 30-second retention window, a default 128 MiB bound and two seconds of lateness. Its watermark cannot exceed the reviewed prefix. A real connector still needs durable offsets, restart, clock-wrap handling, late correction, gap reporting and measured end-to-end lag.
4. **Personal media.** Require purpose-specific interval authority before processing and serving. Propagate dependencies and revocation through every artifact and sink. Protective delivery needs independent verification of both pixels and sound. Keep sensitive paths closed until those proofs exist.

### Reproduce and assess

Run these from an initialized, isolated fixture checkout. P07 starts browser services and adds synthetic records. Run it separately from other browser suites.

```sh
uv run python -m tools.verify --resume
uv run python -m tools.brief P03
uv run python -m tools.verify P07
uv run python -m tools.verify P39
```

Review the [evaluation record](evaluation.md), [known limits](limitations.md), [rehearsal requirements](release-candidate.md) and [release procedure](release.md). The [packager](../tools/release.py) builds a candidate from a clean committed tree and inventories checksums, schema, image IDs, dependencies, optional model references and open checks. External release requires separate approval. The next access decision belongs to the deployment and privacy owners, with evidence recorded in the [P03 receipt](receipts/P03.md).
