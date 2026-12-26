# Branch comparison and integration record

The comparison uses `complete-revamp` at `61b9068` on 21 December 2026. See the [two-plan crosswalk](adr/0001-product-contract.md) for the deployment decisions and missing acceptance evidence. [The revision list](branch-heads.json) pins all 11 local branches and all nine origin heads checked against `git ls-remote --heads origin`. Local and remote main resolve to the same commit. The review branches contain the isolated pack work. No divergent histories were merged.

[Source inventory](branch-features.csv) contains 1,524 distinct path and Git blob combinations across 19 revisions. [Route inventory](branch-routes.csv) groups 246 static route signatures by feature family. Each row links a signature to the matching refs and source paths. A shared path, route name or symbol does not establish equivalent behavior. Compare the files using `git show <sha>:<path>` or inspect the exact version with `git cat-file -p <blob>`. Run `uv run python -m tools.branch_inventory` to regenerate both tables from the pinned refs. Use `--refresh` only when intentionally replacing the snapshot.

The scanner reads application and test source, styles, selected infrastructure manifests and scripts. Python extraction uses the syntax tree with a fallback for unparseable files. The other languages use patterns. The inventory excludes binary weights, video, database files, documentation, editor metadata and installed dependencies. Dynamic registration, nested router prefixes, inline behavior and runtime readiness require separate checks. Test-only handlers remain in the source inventory and are excluded from product routes. The route table includes 80 signatures in the starting checkout. That count includes pages and shared handlers. The 166 other signatures include alternate spellings and incompatible services. The **workflow or gap** column gives the reason for each decision.

| Review | Count | Meaning |
| --- | ---: | --- |
| in baseline | 80 | Static signature present at the pinned integration revision |
| related | 42 | An existing or newly added local workflow serves a similar purpose |
| partial | 87 | Some of the behavior is available with a narrower input, output or operating scope |
| open | 34 | No corresponding workflow was established |
| excluded | 3 | Camera and re-identification services outside the reviewed local profile |

These counts describe static signatures. They cannot measure completed features or establish runtime compatibility. The scanner emits an unreviewed result for unfamiliar families. The inventory test checks the branch set, signature uniqueness and consistency with the decision table.

## Source lines

Counts below are files and route signatures at the pinned revisions. The two counts in paired rows correspond to the two refs in order.

| Refs | Files | Routes | Distinct work and decision |
| --- | ---: | ---: | --- |
| complete-revamp | 353 | 80 | Keep the single-owner workspace, uploads, policy reviews, jobs, local providers, clip player, search, correction history, graph, tracking and erasure. This is the integration target. |
| origin/complete-revamp | 317 | 76 | Shared owner workspace, local models, policy checks, migration chain and P00–P39 harness. Keep the current implementations and receipts. |
| main and origin/main | 39 | 0 | CLI scan, metadata, transcription, file sidecars, semantic search and agent tools. Batch upload accepts folder selections and matches sibling sidecars. Automatic filesystem discovery, promptable CLI agents and a remote tool server remain separate. |
| review/pack-M | 48 | 0 | Long-media CLI sampling, span checks and recovery work. Native timestamp handling exists locally. Full-rate 120-hour validation remains open. |
| origin/sprint-2-docker-transcribe and review/pack-S | 22 / 23 | 0 | Container transcription and alternate audio providers. Current local speech uses Whisper. No equivalence claim for alternate ASR models. |
| origin/orchestrate and review/pack-O | 175 / 177 | 71 / 71 | Dashboard, tagging, OCR, model councils, feedback, speaker and face workflows. Integrated searchable local text recognition. Council voting, lyrics, enrichment and feedback learning remain open. |
| origin/query-decompose and review/pack-Q | 224 / 226 | 90 / 90 | Typed query constraints, temporal sequence, hybrid ranking, graph relations, inpainting and grounding. Reuse one retrieval API, add strict scene and speech alignment plus two-step sequence search. General agent decomposition, depth, emotion and automatic edits remain open. |
| origin/ingestion-pipeline-cleanup and review/pack-I | 246 / 248 | 84 / 84 | Staged media analysis, system tools, tracking and search diagnostics. Existing prompt-driven masks and new channel rankings cover part of this. No equivalent for every tracker, operating-system dialog or debug view. |
| origin/arch-revamp and review/pack-A | 219 / 221 | 72 / 72 | Chunk ownership, distributed worker coordination, audio events and resource scheduling. Retain the current lease and publish path. Celery deployment and distributed fan-in are unverified. |
| origin/arch-revamp-experiment and review/pack-X | 191 / 193 | 69 / 69 | Repository separation and warm provider ownership. Keep one local encoder process with a memory check before loading a second model. No second service stack was installed. |
| origin/revamp and review/hybrid | 133 / 191 | 42 / 42 | Temporal ranking, snap, duplicates, privacy, masks, stream ingestion, sparse scheduling and active-speaker evidence. Use exact half-open support, timed links and per-source diversity. Live surveillance, continuous streams and verified active-speaker links remain open. |
| new-revamp | 117 | 51 | HAVEN and V-RAG search, graph traversal, speaker-aware timeline, event editing, export and agent transports. Current scope includes timed clips, bounded queries and track context. General agent workflows, entity editing and redacted exports need separate validation. |

## Shared features and gaps

| Family in the route table | Current path | Remaining difference |
| --- | --- | --- |
| Workspace | Dashboard, library selector, settings, one automatic local owner | Additional interactive user pickers conflict with the single-owner requirement. |
| Import | Ingest media, multiple files, folder queue, resumable upload, sidecar, speech, periodic and scene-change frames, rebuild controls | No unrestricted folder crawl, remote fetch or continuous stream intake. |
| Jobs | Progress, attempts, event history, pause, resume, cancel | Full crash recovery and multi-host resource isolation need load tests. |
| Retrieval | All media, Transcript, Video frames, Scene + speech, saved scopes, reranking, corrective retrieval, two-stage Sequence, interval count, duration and first or last occurrence | General plans with negative evidence, arbitrary multi-step chains, learned reranking and streaming agents remain incomplete. |
| Player | Preview, bounded clip playback, adjustable context, frame seek, editable chapter events, cue correction, sampled face boxes, voice turns, mask previews, frame-index inspection | Sprite generation, a complete editor and every old timeline view remain open. |
| Tracking | Tracking & masks, approved screen text, scenes, tracked object labels and playable fragments | No claim of model equivalence across SAM versions, full-video propagation or export-quality coverage. |
| Identity | Faces & voices, reviewed per-recording labels, SFace and speaker comparison, group suggestions, reviewed group removal, selectable photos and voice previews, diarization, overlapping captions | Cross-video identity merges and verified speaker attribution require current opt-in and independent verification. |
| Links | Evidence graph and Sequence search | Timing overlap provides context. It cannot validate speaker identity, friendship or absence. |
| Providers | Local CUDA speech and embedding runtimes, local CPU OCR, optional face, speaker and mask packages | Alternative model councils, visual caption models, audio event encoders, vLLM serving and language qualification remain open. |
| Automation | Local question and evidence workflow | Network agent interoperability, remote MCP, A2A and arbitrary external actions remain separate. |
| Editing | Reversible subtitle changes, mask previews and approved transcript downloads | Event merge and split, generative inpainting and transcoded redaction are incomplete. |
| Governance | Scoped session, approvals, visibility checks, export activity history, withdrawal and deletion | Production identity, policy enforcement and independent privacy review remain open. |
| Relevance | Per-channel clip ratings, ranked evidence and offline evaluation harness | Training and independent multilingual holdout measurements remain open. |
| Operations | Health, per-channel index coverage, local model checks, jobs, resource limits and verification tools | Central monitoring, full metrics dashboards, hardware control and cluster deployment are incomplete. |
| Monitoring | No camera search or re-identification enabled | Requires a separate permitted deployment, policies and evidence. |

## Verification and rollback

The candidate uses synthetic media in a disposable store. [Encoder timings and setup](models.md) distinguish cold from repeated work. The relevant receipts are [P07](receipts/P07.md), [P13](receipts/P13.md), [P17](receipts/P17.md), [P18](receipts/P18.md), [P21](receipts/P21.md), [P22](receipts/P22.md), [P24](receipts/P24.md), [P27](receipts/P27.md), [P28](receipts/P28.md), [P32](receipts/P32.md), [P33](receipts/P33.md), [P34](receipts/P34.md), [P35](receipts/P35.md) and [P37](receipts/P37.md). A test passing on this branch does not validate another revision. No production accuracy, language certification, peak memory, storage per media hour or time-to-search guarantee follows from these results.

To reverse a code change, review the individual phase commit and revert only that change in dependency order. Preserve current permissions, withdrawals and the media store. Disable affected channels pending an approved index rebuild. Do not roll back the policy epoch.

## Candidate checks on 20 December 2026

The test workstation reported an AMD Ryzen 7 7435HS, 23.7 GiB of system memory, an NVIDIA RTX 4060 Laptop GPU with 8,188 MiB and driver 591.66. Development used Python 3.12.16, Node 26.13.0, a dedicated Compose project, a disposable local object directory and loopback test servers. All uploads in this exercise were synthetic. The application profile was fixture with a local owner.

| Change | Starting behavior | Check |
| --- | --- | --- |
| GPU residency | Repeated switches loaded the same weights every time | The generated 32-second probe retained the best blue frame at 16 seconds. [Timings](models.md) include both the slower cold run and faster warm pairs. |
| Query scoring | Each cue required a separate unpack, norm check and dot product | 8,192 vectors yielded the same ordered top 20 in the scalar and batched runs. |
| Aligned search | A broad window could associate a caption with an unrelated frame | Tests keep an exclusive end separate and preserve simultaneous captions. The browser probe verifies a green frame inside the spoken train cue. |
| Silent footage | Dense caption results and small floating-point differences could hide a video in the combined list | A red-to-blue recording appears at 4 seconds in both search paths. Sequence search returns red followed by blue and rejects blue followed by red. |
| Visible text | No end-to-end OCR provider was connected to the worker | The generated sign ORBIT 73 had zero transcript matches. It appeared in screen text and fused search after explicit review. The test deletes it and checks that search returns no observations. |
| Optional analysis | Users had to leave intake to approve additional tasks | The upload test opts into scene detection, verifies the linked job and searches the resulting scenes. Other analyses are off by default. |
| Graph | Only subtitles generated evidence nodes. Invisible hit areas could intercept another node’s drag. | The graph checks independent face and voice tracks, removal on deletion, exact temporal boundaries and all visible pointer centers in a 206-node graph. |
| Revision isolation | Video-scoped handlers could choose inconsistent versions | A disposable database transaction creates two revisions and verifies that only the newest one qualifies for the subsequent permission check. |

Run these commands from a checkout configured with disposable services, generated fixtures and the local models installed. The Playwright commands use the same ports and should run in order.

```powershell
uv run python -m pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv build --wheel
npm.cmd --prefix apps/web run build
npm.cmd --prefix apps/web run test
npm.cmd --prefix apps/web run e2e
npm.cmd --prefix apps/web run e2e -- --config gpu/playwright.config.ts
uv run python -m tools.score_bench
uv run python -m tools.fusion_bench
```

### Current tracking and interface checks

The integration review began at `ef7ca88`. Commit `ee7f71f` uses one SAM 2.1 Tiny session per approved clip. The prior adapter started a new session every 23 frames. Both versions followed a generated disk on a simple background. The following results apply only to generated media on this workstation.

| Probe | Frames | Minimum visible-mask IoU | Seconds |
| --- | ---: | ---: | ---: |
| Previous forward run | 52 | 0.9339 | 27.34 |
| Current forward run | 52 | 0.9327 | 24.48 |
| Current reverse run | 52 | 0.9344 | 25.53 |
| Current forward run with a post covering part of the subject | 52 | 0.8910 | 26.29 |

The score measures intersection divided by union with the known visible disk area. The forward run got faster in this comparison and its minimum overlap fell by 0.0012. Neither result establishes an accuracy improvement on real footage. The partial occlusion case had a maximum centroid error of 0.83 pixels. In a separate disappearance check the adapter stopped after 25 frames. The editor retains a five-second and 120-frame limit, stops at gaps or loss, and requires a new approval for each extension. Full occlusion and reacquisition remain open.

Run the measurements after setting up [the local GPU adapter](ui.md). Each invocation generates its own recording in a temporary directory.

```powershell
$python = ".local/masks-gpu/Scripts/python.exe"
& $python -m tools.check_motion
& $python -m tools.check_motion --reverse
& $python -m tools.check_motion --disappear
& $python -m tools.check_motion --occlusion
```

The search scoring benchmark on 8,192 generated 1,024-dimensional vectors produced identical top 20 results. The five-run medians were 517.874 ms for scalar scoring and 26.623 ms for batched scoring. These measurements exclude query encoding and storage.

A separate run used a 32-second, 25 fps generated video with a blue interval starting at 16 seconds. It produced 33 visual samples in 7.139 seconds. The best match was at 16,000 ms. The first image and text query pair took 12.065 seconds and two repeats took 0.027 and 0.025 seconds. This result excludes upload and publication. There is no accuracy estimate for real recordings or languages from this test.

### Current integration results

| Local change | Evidence and limits |
| --- | --- |
| Batch intake | The browser test pairs subtitle sidecars, applies one batch review and follows two independent indexing jobs. Ambiguous sidecars are excluded. |
| Mask and face review | Selecting a face in the player opens its measured sample. The player highlights approved saved masks. The editor supports outline, blur, cover and refinement. No protective export was issued. |
| Group changes | The test removes one face and keeps the second face, the voice group and an independent SAM mask. It then removes the named voice group. Reanalysis can rediscover appearances. |
| Coverage | Settings distinguishes installed encoders from the recorded frame, cue, scene, OCR, face, voice and mask counts. The GPU test checks channel counts before removal and denies reads after deletion. |
| Ratings | The service validates source access and the requested time. A repeat with the same key does not double count. It retains the channel, outcome and account scope without the query, source ID or moment. |
| Transcript downloads | Previews expire after five minutes. Correction invalidation, replay rejection, current corrected text, audit history and formula-safe CSV tests passed. These approvals cover non-personal transcript text only. |
| Concurrent deletion | A playback request deadlocked during one deletion, despite the browser assertions succeeding. The API now locks the library before a revision. The regression sends twelve concurrent byte-range reads while removing the source. Each returns partial content or becomes unavailable. |

The current application changes run from `ef7ca880344d390df8413d18bba0f9ceea3e6ce9` through `a229658`. The final local runs passed 102 Python tests, 7 Vitest cases, 35 standard Chromium scenarios and 6 model-backed Chromium scenarios with no skips. The final test-server logs contained no deadlock, ASGI exception or React key warnings. Ruff, formatting, mypy, type checking, OpenAPI generation, the frontend build, the isolated wheel check and a repeated inventory comparison passed. No private recording was used. P03 remains the first open release gate. These checks cover the local candidate only.

### Earlier comparison

The application changes run from `e3565d1ab284975757af61e48e13a8dd60cf0c75` through `8a4a22f2ca8ad7061547d075abebba8d5489ab0a`. The final suite runs passed 89 Python tests, 6 Vitest cases, 31 standard Chromium tests and 6 model-backed Chromium scenarios. No tests were skipped in these runs. The graph checks also passed three consecutive repetitions. Ruff, formatting, mypy, the frontend build, schema generation and the Python wheel build succeeded. Repeating the source inventory from the snapshot produced no tracked differences. Only the integration branch advanced.

The early failures involved a silent result dropping out of a crowded ranking and a drag reaching the wrong node in dense graph layouts. The final runs include regression tests for both. The decision remains local development only. P00 through P02 have complete acceptance records. P03 remains the first open release gate. Keep production promotion blocked until the outstanding proofs in the phase receipts are reviewed.

## After the pinned comparison

The current search page requests server-sent events from the existing library search POST. This restores early subtitle results before final multimodal ranking. The historical streaming GET route stays out of the application. The route counts above continue to describe the pinned snapshot.
