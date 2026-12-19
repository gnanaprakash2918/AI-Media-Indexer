# Branch comparison and integration record

The starting point for this review was `complete-revamp` at `e3565d1`. [The revision list](branch-heads.json) pins all 11 local branches and all nine origin heads checked against `git ls-remote --heads origin`. Local and remote main resolve to the same commit. The review branches contain the isolated pack work. No divergent histories were merged.

[Source inventory](branch-features.csv) contains 1,387 distinct path and Git blob combinations across 19 revisions. [Route inventory](branch-routes.csv) groups 232 static route signatures by feature family. Each row links a signature to the matching refs and source paths. A shared path, route name or symbol does not establish equivalent behavior. Compare the files using `git show <sha>:<path>` or inspect the exact version with `git cat-file -p <blob>`. Run `uv run python -m tools.branch_inventory` to regenerate both tables from the pinned refs. Use `--refresh` only when intentionally replacing the snapshot.

The scanner reads application and test source, styles, selected infrastructure manifests and scripts. Python extraction uses the syntax tree with a fallback for unparseable files. The other languages use patterns. The inventory excludes binary weights, video, database files, documentation, editor metadata and installed dependencies. Dynamic registration, nested router prefixes, inline behavior and runtime readiness require separate checks. The route table includes 61 signatures in the starting checkout. That count includes pages and shared handlers. The remaining signatures include alternate spellings and incompatible services. They are not 171 verified missing features.

## Source lines

Counts below are files and route signatures at the pinned revisions. The two counts in paired rows correspond to the two refs in order.

| Refs | Files | Routes | Distinct work and decision |
| --- | ---: | ---: | --- |
| complete-revamp | 252 | 61 | Keep the single-owner workspace, uploads, policy reviews, jobs, local providers, clip player, search, correction history, graph, tracking and erasure. This is the integration target. |
| origin/complete-revamp | 185 | 38 | Earlier contracts, migration chain and P00–P39 harness. Keep the current implementations and receipts. |
| main and origin/main | 39 | 0 | CLI scan, metadata, transcription, file sidecars, semantic search and agent tools. Reuse the current upload path. Folder discovery, promptable CLI agents and a remote tool server remain separate. |
| review/pack-M | 48 | 0 | Long-media CLI sampling, span checks and recovery work. Native timestamp handling exists locally. Full-rate 120-hour validation remains open. |
| origin/sprint-2-docker-transcribe and review/pack-S | 22 / 23 | 0 | Container transcription and alternate audio providers. Current local speech uses Whisper. No equivalence claim for alternate ASR models. |
| origin/orchestrate and review/pack-O | 175 / 177 | 71 / 71 | Dashboard, tagging, OCR, model councils, feedback, speaker and face workflows. Integrated searchable local text recognition. Council voting, lyrics, enrichment and feedback learning remain open. |
| origin/query-decompose and review/pack-Q | 224 / 226 | 90 / 90 | Typed query constraints, temporal sequence, hybrid ranking, graph relations, inpainting and grounding. Reuse one retrieval API, add strict scene and speech alignment plus two-step sequence search. General agent decomposition, depth, emotion and automatic edits remain open. |
| origin/ingestion-pipeline-cleanup and review/pack-I | 246 / 248 | 84 / 84 | Staged media analysis, system tools, tracking and search diagnostics. Existing prompt-driven masks and new channel rankings cover part of this. No equivalent for every tracker, operating-system dialog or debug view. |
| origin/arch-revamp and review/pack-A | 219 / 221 | 72 / 72 | Chunk ownership, distributed worker coordination, audio events and resource scheduling. Retain the current lease and publish path. Celery deployment and distributed fan-in are unverified. |
| origin/arch-revamp-experiment and review/pack-X | 191 / 193 | 69 / 69 | Repository separation and warm provider ownership. Keep one local encoder process with a memory check before loading a second model. No second service stack was installed. |
| origin/revamp and review/hybrid | 133 / 191 | 42 / 42 | Temporal ranking, snap, duplicates, privacy, masks, stream ingestion, sparse scheduling and active-speaker evidence. Use exact half-open support, timed links and per-source diversity. Live surveillance, continuous streams and verified active-speaker links remain open. |
| new-revamp | 117 | 51 | HAVEN and V-RAG search, graph traversal, speaker-aware timeline, event editing, export and agent transports. Current scope includes timed clips, bounded queries and track context. Iterative agents, entity editing and redacted exports need separate validation. |

## Shared features and gaps

| Family in the route table | Current path | Remaining difference |
| --- | --- | --- |
| Workspace | Dashboard, library selector, settings, one automatic local owner | Additional interactive user pickers conflict with the single-owner requirement. |
| Import | Ingest media, resumable upload, sidecar, speech, periodic and scene-change frames, rebuild controls | No unrestricted folder crawl, remote fetch or continuous stream intake. |
| Jobs | Progress, attempts, event history, pause, resume, cancel | Full crash recovery and multi-host resource isolation need load tests. |
| Retrieval | All media, Transcript, Video frames, Scene + speech, saved scopes, two-stage Sequence | General plans with negative evidence, arbitrary multi-step chains, learned reranking and streaming agents remain incomplete. |
| Player | Preview, clip playback, frame seek, cue correction, timeline, frame-index inspection | Sprite generation, a complete editor and every old timeline view remain open. |
| Tracking | Tracking & masks, approved screen text, scenes, tracked object labels and playable fragments | No claim of model equivalence across SAM versions, full-video propagation or export-quality coverage. |
| Identity | Faces & voices, anonymous local appearances, diarization, overlapping captions | A voice number cannot name a person. Identity merges, cross-video biometric linking and naming require current opt-in and independent verification. |
| Links | Evidence graph and Sequence search | Timing overlap provides context. It cannot validate speaker identity, friendship or absence. |
| Providers | Local CUDA speech and embedding runtimes, local CPU OCR, optional face, speaker and mask packages | Alternative model councils, visual caption models, audio event encoders, vLLM serving and language qualification remain open. |
| Automation | Local question and evidence workflow | Network agent interoperability, remote MCP, A2A and arbitrary external actions remain separate. |
| Editing | Reversible subtitle changes and mask previews | Event merge and split, generative inpainting, transcoded redaction and downloadable exports are incomplete. |
| Governance | Scoped session, approvals, visibility checks, withdrawal and deletion | Production identity, policy enforcement and independent privacy review remain open. |
| Relevance | Ranked evidence and offline evaluation harness | User feedback, training and independent multilingual holdout measurements remain open. |
| Operations | Health, local model checks, jobs, resource limits and verification tools | Central monitoring, full metrics dashboards, hardware control and cluster deployment are incomplete. |
| Monitoring | No camera search or re-identification enabled | Requires a separate permitted deployment, policies and evidence. |

## Verification and rollback

The candidate uses synthetic media in a disposable store. [Encoder timings and setup](models.md) distinguish cold from repeated work. The relevant receipts are [P13](receipts/P13.md), [P21](receipts/P21.md), [P22](receipts/P22.md), [P27](receipts/P27.md), [P32](receipts/P32.md), [P34](receipts/P34.md) and [P35](receipts/P35.md). A test passing on this branch does not validate another revision. No production accuracy, language certification, peak memory, storage per media hour or time-to-search guarantee follows from these results.

To reverse a code change, review the individual phase commit and revert only that change in dependency order. Preserve current permissions, withdrawals and the media store. Disable affected channels pending an approved index rebuild. Do not roll back the policy epoch.
