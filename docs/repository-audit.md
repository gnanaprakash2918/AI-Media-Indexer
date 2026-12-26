# Repository audit

**26 December 2026 · Revision `f90fbc7bb0b6` · Local development candidate**

## Follow-up on all 16 findings

The findings below describe the audited revision. The local fixes and evidence are
listed here. [The phase ledger](progress.json) records the remaining acceptance work.

| Findings | Change and local evidence | Limits |
| --- | --- | --- |
| DX-01 | [P00](receipts/P00.md) reports missing tools together and replaces an earlier successful log on failure. | External tools still need installation. |
| SECURITY-01, SECURITY-02 | [P03](receipts/P03.md) waits for commit before acknowledging withdrawal. A worker removes scoped SQL projections, resumes in batches and confirms an empty inventory before recording a receipt. | Only the documented local SQL destination is covered. Personal processing, external sinks, backups and live consent remain gated. |
| BUG-02, BUG-03 | [P06](receipts/P06.md) restores the upload language, locks it while resuming and tolerates denied browser storage. | Memory-only state cannot survive a tab reload. |
| BUG-04, BUG-05 | [P06](receipts/P06.md) reserves objects before writing and delays failed disposal retries so later work can proceed. | Apply migration 022 before running the updated worker. |
| DEPS-01 | [P10](receipts/P10.md) covers the shared GPU lock, repeat installation and both model imports. | Weight-dependent quality and memory tests remain separate. |
| BUG-01 | [P20](receipts/P20.md) counts allowed captions after filtering. The synthetic library and selected recording now agree. | The graph still limits display to 100 eligible captions. |
| PERF-01 | [P22](receipts/P22.md) and [P27](receipts/P27.md) use up to 512 rows per list on **Load all** continuations. With 1,000 ordered hits and a 20-row first page, fingerprinting visits 1,104 rows across three requests. | Every request rebuilds the authorized prefix. This reduces requests and repeated work. It does not put a constant bound on arbitrarily deep searches. |
| PERF-02 | [P22](receipts/P22.md) aligns up to 128 approved revisions per query, joins on revision and preserves exclusive ends. | Timestamp and selected vector reads for matching recordings remain separate. |
| DEBT-01 | [P22](receipts/P22.md) generates catalog, search variant and parsed event types and compares JSON and streamed evidence. | Channel-specific evidence dictionaries retain additional fields. |
| DIRECTION-01 | [P23](receipts/P23.md) reports gaps, capture lag and replayed coverage at three speeds on a generated file. | The offline report cannot authorize publication. |
| DOCS-01 | [P27](receipts/P27.md) separates the full recording chooser, pageable results and bounded review calls in the [guide](ui.md). | Broad searches can still consume substantial memory. |
| TEST-01 | [P36](receipts/P36.md) exercises actual denial replay, conflict rollback, job leases, session clearing and projection cleanup against isolated database schemas. | Restore of live external stores is unverified. |
| TEST-02 | [P39](receipts/P39.md) checks each receipt against its ledger digest and registered commands, with malformed and missing evidence tests. | The package remains a candidate until all phases and independent review are complete. |

## Original findings

The graph can report an empty library even when an older recording has searchable captions. Fix that first for the local demo. Before shared use, make withdrawal acknowledgments durable and prove that the cleanup worker can finish each requested purge. The [earlier production review](production-audit.md) and [release gates](progress.json) still apply.

| Where to start | Findings | First proof |
| --- | --- | --- |
| Graph and search | BUG-01, PERF-01, PERF-02 | The library and recording views agree on eligible captions. Compare ordered IDs and SQL counts as the library grows. |
| Withdrawal and restore | SECURITY-01, TEST-01, SECURITY-02 | A second connection sees the denial at acknowledgment. Restores preserve it and every supported destination confirms cleanup. |
| Upload recovery | BUG-02 through BUG-05 | Pause, resume and retry preserve the selected language, keep the view usable and leave no abandoned objects. |
| Release and maintenance | DX-01, DOCS-01, TEST-02, DEBT-01, DEPS-01 | A clean checkout exposes missing tools, incomplete evidence and changed response shapes before handoff. |
| Live replay experiment | DIRECTION-01 | A generated feed shows the exact intervals that need review after capacity loss. |

## How to read the findings

The findings are in recommended order across all nine categories. The order weighs impact against effort, confidence and the chance of a regression. Effort includes tests. S means hours, M about a day and L several days. Risk describes the proposed change. Evidence locations refer to the revision above, including when line numbers later move. Measurements used synthetic inputs. No live identity provider, private recordings, external streams or GPU inference were required.

### [BUG-01] Count eligible captions before limiting the graph

- **Evidence** — `src/indexer/api/routes/review.py:240` caps the SQL result at 101 captions. `src/indexer/api/routes/review.py:244` checks each row separately and derives `limited` from the survivors. `apps/web/src/features/graph/Explorer.tsx:414` uses that flag to warn about missing rows. `src/indexer/api/routes/search.py:594` already checks distinct revisions in batches for transcript search.
- **Impact** — In a rolled-back PostgreSQL fixture, 101 recent captions with stale reviews hid the one eligible older caption. Library view returned zero items and `limited=false`. Selecting the older recording returned one. Even 101 cues on one approved recording took 101 policy calls and 118 SQL statements for the whole graph request.
- **Effort** — M
- **Risk** — MED. A paging change can disturb ordering or count withheld records.
- **Confidence** — HIGH. Reproduced with the real graph handler and policy decisions.
- **Fix sketch** — Stream ordered rows and batch decisions under the same library lock until 101 authorized captions survive or the stream ends. Regress both cases above, including a statement-count bound and a check that the extra visible row alone controls caption truncation.

### [SECURITY-01] Commit withdrawals before confirming them

- **Evidence** — `src/indexer/api/routes/privacy.py:44` uses the default request-scoped transaction. `src/indexer/api/routes/privacy.py:83` returns a restriction acknowledgment after writing the denial and invalidation. `src/indexer/api/deps.py:29` finishes the transaction on dependency exit. `apps/web/src/features/privacy/Permissions.tsx:50` treats a successful reply as confirmation. `tests/test_p03_access.py:217` replaces that transaction with a single uncommitted connection.
- **Impact** — A late commit failure can leave the participant with a successful response for a withdrawal that was rolled back. In an isolated ASGI timing check using the repository dependency, response headers and body preceded transaction exit. Function scope reversed that order. This measured ordering only. No real withdrawal failed during testing.
- **Effort** — M
- **Risk** — MED. Authorization and mutation must still use one transaction and the same library lock.
- **Confidence** — HIGH.
- **Fix sketch** — Use a function-scoped write boundary shared with authorization, following the upload pattern. Test commit failure before the first response byte, read the denial from a second connection at acknowledgment and verify that retrying produces one task.

### [TEST-01] Exercise denial replay during restore in the automated suite

- **Evidence** — `tools/restore.py:39` copies denials and compares their full contents. `tools/restore.py:52` removes sessions and pauses running jobs. `tests/test_p36_restore.py:30` tests epoch reconciliation and `tests/test_p36_restore.py:103` checks withdrawal against the original connection. `docs/receipts/P36.md:43` records a separate manual restore exercise.
- **Impact** — The three P36 tests can pass if the database replay step stops copying newer denials or clearing sessions. A manual check already defines the expected behavior, making this a useful prerequisite for changes to withdrawal and recovery.
- **Effort** — M
- **Risk** — LOW. The test needs disposable source and target databases with no connection to a serving gateway.
- **Confidence** — HIGH. No committed test calls `restore.replay`.
- **Fix sketch** — Automate the synthetic two-database case with a newer denial, a stale session and a running job. Assert successful replay, repeatability and full rollback when an existing denial has conflicting contents.

### [BUG-02] Keep the selected language consistent when resuming an upload

- **Evidence** — `apps/web/src/features/ingest/ImportWizard.tsx:310` unlocks controls while paused, including the language selector at `apps/web/src/features/ingest/ImportWizard.tsx:772`. `apps/web/src/features/ingest/transfer.ts:108` reloads the saved transfer and only sends language on creation. `src/indexer/api/routes/uploads.py:127` omits language from status. `src/indexer/worker/stages/index.py:316` reads the stored media language for processing.
- **Impact** — A reviewer can select one language and submit audio for recognition in another. In a four-byte client fixture with two parts, the actual transfer helper paused with English selected, resumed with Tamil and completed with the original English registration. This used an in-memory API double and did not run recognizers.
- **Effort** — S
- **Risk** — LOW. Keep existing resumable handles valid and preserve automatic detection.
- **Confidence** — HIGH.
- **Fix sketch** — Return the registered language with status and show it on resume. Require an explicit restart for a changed language, or support a validated metadata update before completion. Test pause, reload and a bound subtitle.

### [BUG-03] Keep the import screen usable when session storage is blocked

- **Evidence** — `apps/web/src/features/ingest/transfer.ts:20` reads browser storage without handling exceptions. `apps/web/src/features/ingest/ImportWizard.tsx:839` invokes that helper during render. `apps/web/src/features/ingest/ImportWizard.tsx:248` reads the saved ID before cancellation error handling. `apps/web/src/features/ingest/transfer.ts:127` persists the handle after the server has accepted the transfer.
- **Impact** — An unavailable store can break the import view before the user chooses a file. A failed write after registration can leave the user unsure which transfer to resume. A throwing storage double propagated `SecurityError` from `hasTransfer`.
- **Effort** — S
- **Risk** — LOW. Recovery must preserve the original transfer and retry token.
- **Confidence** — HIGH.
- **Fix sketch** — Handle reads, writes and removal through one storage adapter. Report unavailable resume storage before starting a transfer and retain an in-memory handle for recovery if storage fails later. Test denied access and a write failure after the first response.

### [SECURITY-02] Finish withdrawal tasks and verify cleanup by destination

- **Evidence** — `src/indexer/api/routes/privacy.py:78` inserts a pending projection purge. `src/indexer/db/tables.py:847` defines receipts. `src/indexer/worker/__main__.py:93` calls the storage sweep, which reads local deletion events at `src/indexer/storage/purge.py:40`. `tests/test_p03_access.py:302` asserts that one task was scheduled.
- **Impact** — Withdrawal fences reads, but the repository has no consumer of the pending projection tasks or writer of their completion receipts. Operators cannot demonstrate cleanup or reconcile it after a restore. Personal search is already disabled and must remain gated.
- **Effort** — L
- **Risk** — HIGH. A bad dependency mapping could delete unrelated evidence or leave a derivative behind.
- **Confidence** — HIGH. Checked references to the task and receipt tables across the repository.
- **Fix sketch** — Start with an idempotent worker for one destination, persisting progress and validating the resulting inventory before recording completion. Test interruption, repeated delivery, unrelated evidence and restore against current denials. Expand only to explicitly supported destinations.

### [BUG-04] Reserve upload object keys before writing bytes

- **Evidence** — `src/indexer/api/routes/uploads.py:243` creates a staged part before its SQL insert. `src/indexer/api/routes/uploads.py:276` promotes an assembled source before registration at `src/indexer/api/routes/uploads.py:361`. `src/indexer/storage/discard.py:108` discovers staged keys through stored part rows. `src/indexer/worker/stages/index.py:268` already reserves output keys for worker attempts.
- **Impact** — A crash or database rollback after the storage write can leave bytes outside transfer cleanup. Two calls to the real assembler with the same synthetic part produced two distinct source keys, both present in temporary storage. That confirms the retry cost, without simulating a process crash.
- **Effort** — L
- **Risk** — HIGH. Cleanup must never remove a registered original or race a live upload.
- **Confidence** — HIGH.
- **Fix sketch** — Reserve explicit stage and destination keys durably with a transfer lease before writing. Retire the reservation atomically on successful registration. Inject failures after staging, promotion and SQL rollback, then verify that only unclaimed objects are collected.

### [PERF-01] Bound the work of loading every search page

- **Evidence** — `apps/web/src/features/search/SearchPage.tsx:457` automatically follows each cursor for Load all. `src/indexer/api/routes/search.py:286` expands the requested prefix and reruns retrieval. `src/indexer/api/routes/search_pages.py:57` fingerprints the previous prefix and then the next one. `tests/test_p22_pages.py:66` covers changed scope and edited evidence.
- **Impact** — With one list of 1,000 synthetic hits and pages of 20, a counting iterator around the real page helper observed **49,000 row visits** for fingerprinting alone. The 49 prefixes of lengths 20 through 980 each get hashed twice. This grows quadratically in page count at fixed width. Retrieval, inference and browser rendering are additional costs.
- **Effort** — L
- **Risk** — HIGH. A stale ranking can misorder evidence or survive a policy change.
- **Confidence** — HIGH for the operation count. Production latency is unmeasured.
- **Fix sketch** — Benchmark 1, 10 and 50 pages. Compare bounded server-side ranking snapshots with keyset pagination for deterministic transcript searches. Reauthorize every page, invalidate changed scopes and compare complete ordered IDs, citations and stop/resume behavior with the current results.

### [BUG-05] Give failed disposal tasks a retry delay

- **Evidence** — `src/indexer/storage/discard.py:67` always picks the ten oldest eligible tasks. `src/indexer/storage/discard.py:76` logs a removal failure and leaves that task unchanged. `src/indexer/worker/__main__.py:92` runs the periodic sweep. `tests/test_p06_upload.py:62` retries one named task after a temporary failure.
- **Impact** — If the ten oldest eligible tasks keep failing, every unfiltered sweep can select those same ten. Later tasks awaiting background cleanup can wait indefinitely even when their files are removable.
- **Effort** — M
- **Risk** — MED. Retries must respect active job reservations and remain safe after partial deletion.
- **Confidence** — HIGH for a single sweeper with ten persistent failures.
- **Fix sketch** — Store the next retry time and attempt count, then order due tasks deterministically. Test ten persistently busy objects followed by a removable one, including worker restart and eventual recovery.

### [DX-01] Report missing verification prerequisites before starting a phase

- **Evidence** — `README.md:25` directs users to P00 before `README.md:32` introduces Docker and the media tools. `tools/verify.py:129` probes every binary for all phases. `tools/verify.py:162` gathers versions before opening the per-phase log or entering its error handler.
- **Impact** — A fresh checkout missing one tool fails before recording the attempted gate. Even a Python-only check can stop at the first absent browser or container tool, leaving the previous log in place.
- **Effort** — S
- **Risk** — LOW. Preserve all required tool checks and distinguish missing tools from passing tests.
- **Confidence** — HIGH.
- **Fix sketch** — Move the prerequisites ahead of P00, report all missing tools in one preflight and record the failed attempt. Test missing executables and unavailable Compose while a previous successful log exists.

### [DOCS-01] Correct the search guide’s two 100-item limits

- **Evidence** — `docs/ui.md:142` limits the recording picker to 100 in the guide. `src/indexer/api/routes/search.py:95` collects every eligible batch and `apps/web/src/features/search/SearchPage.tsx:807` renders all supplied recordings. `docs/ui.md:82` describes a blanket 100-interval auxiliary search limit. `src/indexer/api/routes/similar.py:416` removes that limit for pageable retrieval.
- **Impact** — Reviewers may abandon an older recording or narrow a search unnecessarily. The guide also obscures why the recording picker gets larger as the library grows.
- **Effort** — S
- **Risk** — LOW. Keep the actual limits for bounded review paths explicit.
- **Confidence** — HIGH.
- **Fix sketch** — Distinguish the full recording picker, pageable All media results and bounded review requests. Check the wording against a library with more than 100 recordings and a query with more than 100 matching intervals.

### [TEST-02] Cover missing verification evidence in release status tests

- **Evidence** — `tools/checkpoint.py:37` checks input fingerprints when recording results. `tools/release.py:106` looks at phase names, state, blockers and check exits when packaging. `tests/test_p39_candidate.py:128` accepts 40 rows containing only state, an empty blocker list and one zero exit. `docs/release.md:3` calls for rerunning affected checks on changed inputs.
- **Impact** — The status function returned `ready_for_review` for that synthetic ledger without any revision identifiers or receipts. Reviewers cannot distinguish missing evidence from tested inputs using that label alone. The actual ledger still yields `candidate`, and independent approval is required.
- **Effort** — M
- **Risk** — MED. Earlier valid evidence can predate unrelated documentation changes.
- **Confidence** — HIGH.
- **Fix sketch** — Validate each phase’s recorded revision and matching receipt with its actual command list. Test missing and conflicting records and explicitly track affected phases for reruns. Avoid requiring every historical digest to equal the latest checkout.

### [DEBT-01] Generate response types for the most frequently changed search paths

- **Evidence** — `apps/web/openapi.json:3044` declares an empty JSON schema for successful search. `apps/web/src/api/client.ts:22` lets the caller supply the return type. `apps/web/src/features/search/SearchPage.tsx:92` maintains a separate result interface. `.github/workflows/ci.yml:33` regenerates and compares the schema and TypeScript output.
- **Impact** — Of 73 operations, 63 return JSON on success and 55 of those declare an empty schema, including search, recordings and jobs. The other 10 return HTTP 204. A changed result field can pass generation and TypeScript checks. The last 60 commits at the audited revision touched SearchPage 15 times and the search route 13 times.
- **Effort** — M for the first catalog contract, L across the search variants.
- **Risk** — MED. Response validation can drop fields if variants and optional channels are incomplete.
- **Confidence** — HIGH.
- **Fix sketch** — Define the three catalog response shapes and generate their types first. Follow with discriminated search variants and an explicit contract for progress, preview, result and error events. Compare collected and streamed results on the same fixture.

### [PERF-02] Batch caption alignment across approved compound-search candidates

- **Evidence** — `src/indexer/api/routes/compound.py:191` batches permission checks. `src/indexer/api/routes/compound.py:221` then calls alignment once per eligible source. `src/indexer/api/routes/compound.py:94` executes the overlap query for one revision. `src/indexer/api/routes/compound.py:105` reads frame timestamps for each source with aligned spans. `src/indexer/api/routes/compound.py:119` fetches the selected vector blocks.
- **Impact** — With a ready visual provider and N eligible sources, the path issues N alignment queries even if none have a qualifying topic. Each qualifying source adds a timestamp query plus the necessary vector reads. This count follows from the loop. Its share of wall time is unmeasured.
- **Effort** — L
- **Risk** — MED. Shared timestamps and repeated names can create incorrect cross-recording joins.
- **Confidence** — HIGH for query counts.
- **Fix sketch** — Measure SQL calls and peak memory for 1, 32 and 128 eligible sources. Batch interval alignment by revision with explicit equality on every join, preserving half-open boundaries, topic checks, confidence and citation order. Keep vector reads selective.

### [DEPS-01] Lock the shared GPU environment for Ask AI and masks

- **Evidence** — `src/indexer/providers/grounding.py:12` and `src/indexer/providers/mask.py:24` select the same Windows GPU interpreter. `docs/models.md:85` creates it with direct package pins for Ask AI. `docs/ui.md:290` creates it again for masks with additional dependencies. `profiles/ocr.lock:2` shows the existing generated lock approach for another optional runtime.
- **Impact** — Neither GPU recipe fixes the whole dependency tree. Two operators can install different transitive versions for the same weights, and rebuilding one shared environment can affect the other feature. There is no evidence here of a specific incompatible release.
- **Effort** — M. Expect roughly six files for inputs, a lock, both guides, the package inventory and a smoke check.
- **Risk** — MED. CUDA wheel selection and the optional CPU fallback must stay separate.
- **Confidence** — HIGH for the reproducibility gap.
- **Fix sketch** — Generate one Windows GPU lock with explicit wheel sources and document the additional mask requirements. Validate clean and incremental installation in disposable environments, then check both model entry points. Keep the existing runtime intact until paired checks pass.

### [DIRECTION-01] Prototype a replay report that shows where live coverage was lost

- **Evidence** — `BUILD.md:639` calls for durable replay and fragment checkpoints. `src/indexer/media/live.py:19` stores one gap flag for the whole ring. `src/indexer/media/live.py:44` computes the watermark from review and lateness. `src/indexer/media/live.py:50` already provides paced file input. `tests/test_p23_live.py:10` checks eviction and a watermark in the same replay.
- **Impact** — An operator evaluating a fast feed needs to see which time ranges require review or replay. A single flag cannot distinguish one brief loss from repeated gaps or identify the affected interval. The existing paced source makes this measurable before a real connector is available.
- **Effort** — M for a design experiment only. The full live pipeline needs separate estimation.
- **Risk** — LOW for an offline report. A provisional watermark must never grant publication rights.
- **Confidence** — HIGH that the need is documented. The presentation is a product choice.
- **Fix sketch** — Replay a generated clip at 1×, 2× and 4× with reordering, byte pressure and a delayed review boundary. Compare event-time loss intervals, capture lag and the safe reviewed prefix. Decide how a reconnect closes a gap and how much history can be retained before designing the operator view.

## Scope and checks

- The review covered application code, worker and storage paths, browser state, CI, lockfiles, tests, the phase ledger and [the product decision](adr/0001-product-contract.md). It sampled critical workflows across the repository. No deployment or external media was exercised.
- `uv run python -m tools.verify --resume` passed 8 P02 and 11 P03 tests. A separate run of the P20 graph, P22 paging, P23 live, P36 restore and P38 rehearsal test files passed 25 tests. Web type checking and all 34 Vitest tests passed. These local runs leave the live gates open.
- `uv lock --check` passed. Read-only `npm audit` and `pip-audit` checks covered the web lock, the Windows Python 3.12 selection from `uv.lock` and the encoders, inference and OCR locks. No high or critical advisory met the reporting threshold. The Python checks returned exit 1 for a [lower-severity advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). Optional environments installed solely from prose and container operating-system packages were outside those scans.
- **Defer a client data-library migration.** `BUILD.md:223` explicitly selects the browser libraries. Replacing the current hooks would leave the graph cutoff and deep paging costs in place. Measure again after correcting those paths.

For the next engineering pass, start with `uv run python -m tools.brief P03` for the first open dependency. The graph regression and upload tests can proceed with synthetic data while provider qualification is pending.
