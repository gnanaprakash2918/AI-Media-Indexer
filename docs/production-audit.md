# Media Indexer production readiness audit

**24 December 2026 · Local development candidate · Synthetic media only**

The strongest demo is the journey from an approved upload to a cited frame, a corrected subtitle and a repeatable search. Keep the local demo available. Hold shared deployment until identity, withdrawal, independent accuracy testing and recovery have passed. The [phase ledger](progress.json) records those decisions. P03 is the first open dependency.

## What changed in this review

| Problem reproduced | Change | Evidence |
| --- | --- | --- |
| A disconnected event stream could leave an expired workspace visible. Keyboard users had to traverse navigation. | The browser clears the workspace for revalidation at expiry, rechecks on visibility changes and rejects stale session responses. **Skip to content** moves focus without creating a history entry. | [P05 browser tests](../apps/web/e2e/p05.spec.ts) simulate OIDC expiry with the stream disabled. Server authorization still applies on every request. Client clocks and live identity need separate checks. |
| Grid and list controls competed with a second default in Settings. Blocking local storage could break the page. | The recording controls save explicit choices. Back preserves each view. Blocked preferences leave the current page usable. Deletion clears the current view even if cross-tab notification fails. | [P24 browser tests](../apps/web/e2e/p24.spec.ts) exercise reload, Back, blocked storage, mocked deletion and read-only entry. |
| Duplicate names and equal durations made delete and reindex targets ambiguous. Recoverable stages were scattered among other recordings. | Repeated names show a stable ID prefix in the library and coverage selector. The confirmation uses the same label. **Can resume** filters published recordings with a paused, interrupted or retryable stage. | The browser checks filtering, the confirmation dialog, job revision checks and return navigation. Unpublished items remain in intake. |
| Every recording picker requested management fields. Settings fetched poster permissions and evidence counts it never displayed. | [Catalog views](../src/indexer/api/routes/search.py) share revision, generation and permission checks. Summaries omit management work. Names skip rendition joins, playback decisions and evidence aggregates. Existing callers keep the full response. | [P24 measurements](evaluation.md#catalog-fields-by-screen) cover 999 authorized recordings. Compact JSON fell from 225,730 to 172,783 bytes for summaries and 66,026 for names. Names used 4 SQL statements instead of 10. These measurements exclude HTTP and concurrent load. |

### Browser checks

In a 375 × 667 Chromium viewport the All media query box started at 708 px, below the visible area. With [smaller gaps and a responsive heading](../apps/web/src/features/search/search.css#L189) it started at 556 px and ended at 612 px. All seven modes remain visible. Underlining **Inspect index** fixed the axe `link-in-text-block` finding. The [P37 regression](../apps/web/e2e/p37.spec.ts) checks both the input and accessibility at two widths.

A local axe sweep of the default dark theme covered Dashboard, Search, Settings, Jobs, Ingest, Ask AI, Player, Graph, Privacy, Faces and Tracking at 375 × 667 and 1280 × 840. After the fix, all 22 initial views fit horizontally and returned no violations for the WCAG 2.0 and 2.1 A/AA tags. Manual keyboard and screen reader journeys, zoom, light theme contrast, error dialogs and real devices remain open.

## Release blockers

| Order | Owner and scope | Required proof |
| --- | --- | --- |
| 1 | Identity and privacy · P03, P36 | Run the real identity broker and provisioning flow. Exercise tenant isolation, interval consent, signed-out access and role changes with requests in flight. Withdraw access during playback, search, export and worker publication. Restore a prior generation and prove current denials still apply to every store. |
| 2 | Retrieval and evaluation · P34, P35 | Freeze at least 500 independently labeled questions per the [build plan](../BUILD.md), including multilingual and mixed-language cases, negatives, repeated actions and similar distractors. Compare retrieval, timestamps, abstentions, citations and coverage by slice. Include misses and uncertainty. Reject any wrong-source evidence or unexplained regression. |
| 3 | Operations · P37–P39 | Build pinned images with approved providers. Run concurrent ingest and search against the authorized short corpus and a continuous 120-hour recording. Interrupt near completion, resume and compare with a clean run. Test restore, withdrawal, rollback and worker drain with a second operator. Require signed results and a canary decision before widening access. |

Treat [the release checklist](release.md), [known limitations](limitations.md) and [CI workflow](../.github/workflows/ci.yml) as separate evidence. The live workflow requires an approved runner and an explicit dispatch. Local tests cannot close it.

## Next engineering work

Locations refer to the review at `9856572`. Priorities below are recommendations. The first two changes can proceed on generated fixtures while live inputs remain unavailable.

### First, bound the two largest interactive reads

1. **Page the catalog on the server.** [search.py:67](../src/indexer/api/routes/search.py#L67) batches SQL in groups of 512 and still returns every authorized row. [Home.tsx:126](../apps/web/src/features/library/Home.tsx#L126) filters in memory and displays 36 at a time. Implement a cursor on creation time and ID, bound to library, policy epoch, generation and filters. Search and filter across the authorized catalog before computing totals. Supply a direct lookup for the selected recording. Prove the concatenated pages equal the current response with tied timestamps, denied rows and missing posters. Restart a stale cursor safely. Measure bytes, first render, peak memory and p95 at 1,000 and 10,000 items.

2. **Window the transcript and retain whole-recording search.** [ReviewPage.tsx:124](../apps/web/src/features/review/ReviewPage.tsx#L124) requests all cues and filters them during playback. [CorrectionForm.tsx:31](../apps/web/src/features/review/CorrectionForm.tsx#L31) refetches all cues after each edit. [search.py:672](../src/indexer/api/routes/search.py#L672) already supports bounded intervals. Load around the playhead, prefetch the adjacent window, deduplicate overlapping cue IDs and virtualize visible rows. Return the committed correction or fetch that cue alone. Keep full-transcript find, navigation and exports independent of the viewport. Compare all matched IDs, edits, undo, overlapping voices, exact end boundaries and seeks near hour 100.

### Then reduce UI repetition

| Where | Recommendation | Check before merging |
| --- | --- | --- |
| [Frame.tsx:98](../apps/web/src/app/Frame.tsx#L98) and [RecordingShelf.tsx:282](../apps/web/src/features/library/RecordingShelf.tsx#L282) | The sidebar has global destinations and the selected recording adds up to 13 links. Keep evidence types visible. Group secondary, recording-specific destinations under a clearly labeled menu on narrow screens. Use consistent names for Search / Find moments, Graph / Connections and Jobs / Indexing. | Retain the source, permissions, active state and Back position. Confirm every action by keyboard at 320 px and with a screen reader. |
| [SearchPage.tsx:576](../apps/web/src/features/search/SearchPage.tsx#L576) and [RecordingTool.tsx:50](../apps/web/src/features/tools/RecordingTool.tsx#L50) | Multiple pages pair the poster strip with a large native selector. Share one source picker with title lookup, a compact current selection and optional visual browsing. | Preserve all-recordings mode, rapid keyboard selection and direct links to off-screen items. Confirm the last authorized recording can be found without mounting every preview. |
| [ReviewPage.tsx:308](../apps/web/src/features/review/ReviewPage.tsx#L308) | The heading repeats people and masks links. Move the current playhead into the scoped masks action before consolidating the two routes. | Opening tracking at 4 seconds must land at 4 seconds and restore review on Back. |
| [ImportWizard.tsx:563](../apps/web/src/features/ingest/ImportWizard.tsx#L563) and [ImportWizard.tsx:929](../apps/web/src/features/ingest/ImportWizard.tsx#L929) | Intake includes a jump link and another full library. Keep the current transfer, unfinished imports and recovery visible. Load the rest on expansion. | Preserve pending files, active progress, retry and focus through refresh events. Surface unavailable session storage before upload. [transfer.ts:102](../apps/web/src/features/ingest/transfer.ts#L102) depends on stored transfer handles. |

### Backend performance and feature priorities

| Priority | Evidence | Next implementation and check |
| --- | --- | --- |
| High | [similar.py:447](../src/indexer/api/routes/similar.py#L447) accumulates scored sources before combining. [index.py:370](../src/indexer/worker/stages/index.py#L370) materializes projected cues on embedding rebuilds. | Profile peak resident memory, database rows and inference time by recording length. Batch cue encoding and spill large intermediate results while retaining global scoring, tie-breaking, citation IDs and all candidates. Compare exact outputs before rollout. |
| High | [index.py:541](../src/indexer/worker/stages/index.py#L541) copies parent publication membership for each generation. [jobs.py:350](../src/indexer/api/routes/jobs.py#L350) rechecks streams roughly once a second. | Measure rows written, lock duration, pool wait and withdrawal delay under concurrent publication and many tabs. Trial shared event notifications with per-user reauthorization. Keep publication atomic and preserve replay and denial checks. |
| High | [OpenAPI](../apps/web/openapi.json) has 52 of 69 operations with an empty JSON success schema, including catalog, jobs and search. | Add explicit response models, starting with all three catalog views. Generate the client from them. Test missing fields, allowed nulls, role-specific omissions, failure states and streamed versus collected search parity. |
| Medium | [RecordingShelf.tsx:239](../apps/web/src/features/library/RecordingShelf.tsx#L239) asks for stats for reviewers. [stats.py:65](../src/indexer/api/routes/stats.py#L65) only accepts the local fixture profile and uses a request-scoped transaction. | Advertise stats capability, skip unsupported calls, and release the connection before slow JSON sends. Prove a slow reader cannot retain the library lock. Keep unavailable counts distinct from zero. |
| Medium | [Health.tsx:12](../apps/web/src/Health.tsx#L12) reports liveness. [main.py:79](../src/indexer/api/main.py#L79) checks dependencies separately. | Give operators a restricted readiness and queue view with oldest job age, last successful publication, provider state and safe retry guidance. Simulate a stopped worker, missing model and unavailable storage. Keep private paths, filenames and queries out of telemetry. |

The local web build produced a 103.17 kB gzip entry script and a separate 15.66 kB gzip Search script. Those are individual chunks. Measure the full network waterfall on a cold browser before changing code splitting. For the next load test, record concurrency, hardware, model revisions, cold and warm p50/p95/p99, peak memory and coverage. The build plan's trial warm p95 targets are 750 ms for retrieval, 2 s for reranked results and 300 ms for cached timeline pages.

## Résumé and interview demo

Use only contributions you can explain and reproduce. Keep the benchmark conditions in the claim.

- Built a React and FastAPI media search workflow with PostgreSQL-backed indexing, timestamped citations, resumable jobs and permission-checked playback.
- Reduced median quoted-caption lookup from 190.81 ms to 28.14 ms on 12,000 generated cues. Verified 64 paired transcript responses and 513 dense scores on a separate regression fixture. [Method and limits](evaluation.md#indexing-and-search-with-unchanged-evidence)
- Reduced a recording selector's JSON payload by 71% and database calls from 10 to 4 on a synthetic library with 999 visible recordings, preserving authorized IDs and order. [Reproduction](../tests/test_p24_library.py)

For a short demo, follow the [fixture guide](../README.md) and use the [studio controls](ui.md). Open Blue Lantern, find the quoted line and jump to the cited moment at four seconds. Correct a subtitle and show the updated search, then undo. Show a paused stage if one is available. Finish with the scoped catalog comparison and explain how a permission change invalidates the view. Describe the 120-hour run, real identity integration and multilingual accuracy as pending work.
