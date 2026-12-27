# Branch parity audit

The comparison uses `origin/main` at `27584bf`, after the merge of #29. The original `complete-revamp` tip on GitHub was `3b5ad2a` from #28. Both tips are in the default branch history. The [snapshot](branch-heads.json) includes every local branch and every remote branch before publishing this integration. Local `complete-revamp` pins `06c4296`, the last functional change, before the inventory itself. Symbolic `origin/HEAD` points to main.

[Source inventory](branch-features.csv) records code, public symbols, CLI options, scripts, manifests and test files by path and Git blob. [Route inventory](branch-routes.csv) records handler and page signatures, responsible branches, implementation files and workflow differences. Use `git show <revision>:<path>` or `git cat-file -p <blob>` with the pinned history. Run `uv run python -m tools.branch_inventory` in the original clone to regenerate the two tables. A fresh clone also needs the historical objects, including the local review pack revisions. The committed tables can be read and tested without those objects. Use `--refresh` only to replace the snapshot.

## What changed

- In **Settings**, the local owner can create an empty library or rename the current one. New libraries have a separate tenant and one reviewer. Switch using the Library selector. No biometric authority is created.
- In **Review**, hover over the timeline to preview playback without seeking. Each WebVTT map and JPEG sheet requires playback permission. A sheet contains up to 16 samples, with at most 10,000 intervals per recording. Samples can be sparse on long media.
- **Edit a silent clip** accepts one fixed rectangle in displayed video pixels and a frame-aligned selection of up to five seconds. Use solid black to cover the area or interpolate from the four edges to conceal it. Interpolation estimates missing colors. It cannot reconstruct hidden details. Only fully reviewed non-personal local media owned by the reviewer qualifies. The server encodes a video-only MP4. It rejects unsupported cadence, mismatched geometry, over 300 frames, over 1080p pixel count or output over 16 MiB. Check the whole clip before authorizing the one-time download. A preview contains the edited pixels. The server rechecks access and matches freshly rendered bytes against the preview for five minutes. A downloaded copy cannot be recalled. Moving subjects and personal media remain outside this workflow.

### API integrations

Under `/api/v1/libraries/{library_id}`, requests require the existing session and writes require the current CSRF header. See the [generated schema](../apps/web/openapi.json).

| Interface | Contract and limits |
| --- | --- |
| `/councils` | The owner can compare local rosters of model names, enable candidates, adjust weights and submit votes for candidate indices. A winner needs an absolute weighted majority including abstentions. Changes last for this API process. This does not install models, enable providers or send media to outside services. |
| `GET /videos/{video_id}/summary` | Extracts up to eight corrected transcript excerpts distributed across the recording. Each quote links to a cue, version and time range. A recording with no eligible text has no summary. |
| `PATCH /events/{event_id}` | Supply the recording, chapter, generation, policy epoch, outline version and an idempotency key. Moving an interior edge adjusts the adjoining interval. Optional caption and OCR annotations are separate from indexed observations. Null clears an annotation. Splitting or merging removes annotations from replaced intervals. Reset restores the original chapter. |
| `POST /mcp` | Read-only JSON-RPC initialize, ping, tools/list and tools/call. The server lists argument schemas for search_media, get_video_hierarchy, ask_vrag and investigate_haven. Fast and corrective retrieval use the current engine. No arbitrary actions or entity mutation. |
| `GET /.well-known/agent.json`, `POST /a2a/tasks`, `GET /a2a/tasks/{task_id}` | The synchronous answer is available once, with the POST. Optional mode vrag uses fast retrieval and haven uses the local corrective loop. Omit video_ids for the whole library or supply one recording. The GET returns status only for the same session, user, library and policy epoch. Each API process keeps up to 1,024 receipts for five minutes. No remote OAuth or durable queue. |
| `POST /eval-queries`, `GET /eval-queries`, `DELETE /eval-queries/{key}` | Explicit reviewer labels use query_text, video_id, start_ms, end_ms and optional language. Storage uses the existing encrypted local saved-query store. Reads check the latest 100 reviewer examples against current revisions, epochs and permissions. Feedback votes stay content-free. Remove test labels before reverting to an older saved-query reader. |
| `GET /metrics/otel`, `GET /system/telemetry` | JSON gauges for the local reviewer's published recordings, approved evidence counts, jobs by state, oldest ready-job age and expired leases. Use `?format=prometheus` for the text format. The counts exclude unowned and unreviewed media. This is a local view of the index, with no host or cluster monitoring. |

## Findings by branch

| Branches | Disposition |
| --- | --- |
| `main`, `origin/main`, `origin/fix/audit-86b43da` | #29 merged the ten audit commits. The merge and the fix head have identical trees. See [the repository audit](repository-audit.md). |
| `origin/complete-revamp`, `complete-revamp` | #28 brought the application and UI into main. The new work above builds on #29 and keeps the single-owner and consent boundaries. |
| `new-revamp` | Already an ancestor. Its earlier application was replaced. Ported library-scoped read-only agent transports. Current graph, chapter and transcript editing and reviewed region exports cover part of its scope. Reviewers can adjust event times, captions and OCR notes. Entity linking and durable investigation remain open. |
| `review/pack-M` | The earlier CLI, sidecar scanner, long ASR checkpoints and agent tools have upload, subtitle, bounded provider and search counterparts. Automatic filesystem discovery, CLI interoperability and full-rate long runs are unverified. |
| `origin/sprint-2-docker-transcribe`, `review/pack-S` | Containerized speech and long audio processing correspond to the local speech worker. NeMo and IndicConformer remain unqualified under #3. |
| `origin/orchestrate`, `review/pack-O` | OCR, tracking, ingestion, feedback and voice review have local counterparts. The owner can compare submitted model votes. Automatic model orchestration, lyrics and external enrichment remain open. |
| `origin/query-decompose`, `review/pack-Q` | The typed planner, two-event sequence, fused retrieval, graph, prompt masks, grounded review and static region editing cover some earlier tasks. Open work includes unconstrained multi-step plans, depth, emotion and full tracking through occlusion. |
| `origin/ingestion-pipeline-cleanup`, `review/pack-I` | Resumable uploads, staged analysis, resource checks, browser selection and channel evidence are available. Arbitrary host paths and remote system changes are outside the workspace. Tracker and diagnostic equivalence remain unverified. |
| `origin/arch-revamp`, `review/pack-A` | SQL leases, fenced publication, chunk ownership and sound observations serve local jobs. Distributed fan-in, alternate encoder services, CLAP and cluster scheduling need separate checks. |
| `origin/arch-revamp-experiment`, `review/pack-X` | Separated repositories, lazy providers, local diarization and warm ranking are present. Fixed a Windows encoder lifecycle regression in #35. Alternative server stacks and provider accuracy remain open. |
| `origin/revamp`, `review/hybrid` | Restored owner library controls, sprites, evaluation labels and scoped metrics. Current access checks, temporal retrieval, generation publishing, job fencing and resource limits cover part of the hybrid work. Live cameras, identity linking, full-rate 120-hour replay and multi-store recovery are unqualified. |

## Reading the results


The 21 refs point to 20 distinct commits with 1,628 source file versions. The 265 signatures include both earlier and newly introduced handlers and pages. The [previous comparison](https://github.com/gnanaprakash2918/AI-Media-Indexer/blob/27584bfc8c23711042536c92464e16ff4c33f45e/docs/branch-comparison.md) records the earlier branch set, additional test runs and implementation history.

| Review | Count | Interpretation |
| --- | ---: | --- |
| in baseline | 91 | Signature already present in the pinned default branch |
| added | 24 | Signature introduced on the integration branch, including support endpoints |
| related | 49 | A comparable user workflow with a different interface |
| partial | 93 | A narrower workflow or a different input, output or operating environment |
| open | 4 | Speaker-to-person linking, external entity enrichment, automatic face identification and the separate CLAP encoder |
| excluded | 4 | Continuous camera search, re-identification, partition maintenance and retention pruning |

The scanner reads Python syntax and matches patterns in other source files. It skips binaries and model data and excludes test handlers from the route table. Router prefixes are not generally expanded. Dynamic registrations, configuration differences, algorithm quality, UI behavior and runtime compatibility need separate checks. A matching signature alone cannot establish parity. The inventory test checks branch coverage, route uniqueness and consistency with the workflow decisions.

## Follow-up and recovery

The totals above describe the pinned snapshot. Later work on the same issues is recorded separately.

| Area | Current behavior and evidence |
| --- | --- |
| Providers | [Installed processor checks](provider-checks.md) cover generated media, scheduler controls, staged processing and timeline arithmetic. Unavailable processors and real long recordings require separate evidence. |
| Edits | [Reviewed exports](architecture.md) support silent static rectangles, including cosmetic blur. A changed policy epoch or deleted recording invalidates the preview. An annotation cannot link people across recordings. |
| Jobs and settings | Cancellation retains job history. An owner may explicitly delete a recording through a stopped job with the matching revision. Local settings cover library names, approved model choices and council modes. No general host configuration editor, cluster retention job or filesystem browser is enabled. |
| Evaluation and operations | A local reviewer may explicitly prune their old labels in one library. Votes retain the channel and outcome only. Scoped JSON and Prometheus gauges exclude other owners' jobs. The [caption probes](../tests/test_p34_relevance.py) check 16 expected and eight absent examples. The [sequence tests](../tests/test_p21_sequence.py) check two ordered steps in one recording. Longer plans and production quality remain unverified. |
| Streaming | [Search recovery](search-recovery.md) covers a single concurrent publication and the repeatable browser check. Two stable GPU searches completed, though the original conflict's cause remains uncertain. See the [P22 receipt](receipts/P22.md) for timings. |

- [Provider and ingestion differences](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/32) include unapproved model weights, alternate pipelines and long-media validation. See also [Tamil ASR](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/3) and [provider selection](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/24).
- [Editing, identity and monitoring](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/33) require separate privacy and product decisions. The local profile prohibits guessing a person's identity. A model vote or a user annotation grants no authority.
- [Operations, evaluation and jobs](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/34) and [all-media search](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/39) track the original differences and search failure.
- See [phase receipts](receipts/) for the local checks and [progress](progress.json) for outstanding evidence. P03 is the first open acceptance gate. The integration remains for local development. Production purge, restore, latency and multilingual quality are unverified.
- Before removing a superseded branch, check its tip against the snapshot or merged PR, retain divergent commits under dated archive tags and preserve local worktrees. Local-only review revisions stay private. To inspect an old version use `git show <revision>`. To resume work use `git switch -c <new-name> <revision>`. Roll back application code to the baseline with current policy and retained volumes, after removing test evaluation labels. Do not reset the data stores.
