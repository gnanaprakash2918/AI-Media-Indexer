# Decision 1 · Local media indexer and release boundaries

21 December 2026 · Engineering candidate

## Decision

Keep the existing single-owner workspace and its automatic local session. Use the current P00–P39 dependency order in [BUILD.md](../../BUILD.md). Keep enterprise sign-in and future distributed deployment separate from the local owner experience. A change in session, policy, allowed source or generation requires fresh checks. Manual labels describe selected evidence within a recording. Similar faces, similar voices and temporal overlap alone cannot establish a person's identity or an active speaker.

Treat the 27 November v2 design, the enterprise clean-branch plan and the hybrid plan as requirements to reconcile. The phase numbers below are local to each document. Use [progress.json](../progress.json) and the [phase receipts](../receipts/) for the actual implementation checkpoints. The [branch comparison](../branch-comparison.md) lists prior implementations, alternate names and incompatibilities. An endpoint signature, model file or an isolated test alone cannot close an acceptance gate.

## Coverage across the two plans

| Enterprise phase | Related v2 work | Exercised locally | Required for qualification or still missing |
| --- | --- | --- | --- |
| 0 · Product and benchmark | P0 | Single owner, synthetic examples, ranked and occurrence scoring, timing and paired comparisons | Licensed, recording-disjoint EN and Tamil test material, two annotators, long recordings, the initial 10-video study and expanded locked benchmark |
| 1 · Foundation | P0 | Locked Python and web dependencies, migrations, CI checks and local packaging tests | Signed artifacts, SBOM and full restore rehearsal on deployment hardware |
| 2 · Identity and access | P0 | Automatic local owner, separate issuer-scoped OIDC path, permission checks and revocation tests | Live IdP, SCIM, full database isolation and withdrawal across every store |
| 3 · Acquisition | P1 | Reviewed multi-file upload, quarantine, subtitles, media probing, playback and frame stepping | Broad VFR, drift, damaged media and proxy-to-source clock qualification |
| 4 · Workers | P1 | Database leases, attempts, job progress, fenced publication, staged rebuilds | Distributed fairness, failure injection across stores, 100+ hour restart and live backlog recovery |
| 5 · Transcript | P2 | Sidecars, local speech recognition and language selection, timed cues with per-window language detection, text corrections | Per-span language routing, forced word alignment, measured diarization and code-switching accuracy |
| 6 · Visual and audio evidence | P2, P4 | Periodic, cut and motion frames, OCR, object and sound observations, local embeddings, seekable chapters and events | CLAP retrieval, per-event multimodal representations, provisional publication, late signals and cross-store generation switching |
| 7 · Selective analysis | P3, P7 | Anonymous face and voice groups, manual edits, prompt-driven SAM tracking, visual evidence verification | Per-event structured captions and summaries, calibrated identity, current per-person opt-in on every path, active-speaker evidence and long occlusions |
| 8 · Retrieval | P4, P5 | Exact and dense matches, track IDs, fused evidence, reranking, sequence and interval queries, streaming caption previews, reviewed citations | Exhaustive typed multi-hop plans, arbitrary predicate negation, progressive results across all channels, scalable dense and sparse index parity and independent score calibration |
| 9 · Review and delivery | P6 | Bounded clips, configurable context, review overlays, chapter navigation, transcript export | Timeline sprites, rendered media redaction, fail-closed export verification and purge proofs |
| 10 · Investigation | P5, P7 | Scoped Ask AI, corrective retry, evidence graph and constrained tools | Durable investigations, OAuth-protected MCP, A2A task lifecycle and remote tool isolation |
| 11 · Operations | P8 | Local model checks, job telemetry, synthetic measurements and recovery scripts | Measured production alerts, signed upgrades, failover, operator rehearsals and real capacity tests |
| 12 · Advanced profiles | P7, P8 | Offline fixtures, time and sparse-stream prototypes on separate review branches | Camera topology and wall-clock coverage, authorized live streams, Tamil and EmbeddingGemma challenger comparisons |

## Speed and quality

Start with generated fixtures. Run the [measurement commands](../evaluation.md) against unchanged inputs, model versions, device and settings. Keep cold and warm results separate. Report time to searchable, wall time, GPU and host peaks, bytes per media hour, queue delay, p50/p95/p99 response time, misses, duplicate claims and results by language. Compare exact boundaries before display padding. Preserve a full-precision comparison path. Quantization, a different model server or reduced sampling requires paired tests on the same labels before promotion.

The enterprise plan's pilot and the larger BUILD.md holdout serve different decisions. Neither is available in this checkout. The first requires approved recordings and labels. Release requires at least 500 held-out questions and the independent checks in the acceptance matrix. Without these inputs, synthetic passes remain local checks. Keep P03 and subsequent dependencies open until their external evidence is supplied.

## Operations and recovery

Use [the local operator guide](../operations.md) and [the model inventory](../models.md). Keep real recordings out of branch experiments. Back out code using the applicable local phase commit while retaining policy, withdrawals, data and volumes. Rebuild only approved evidence in a clean generation. Stop publication for data loss, privacy leakage, missing mandatory evidence or critical accuracy regression. No production rights, commercial model approvals or release sign-off are implied.
