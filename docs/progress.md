# Resume

The machine-readable checkpoint is [progress.json](progress.json). Each phase has a [receipt](receipts/) containing the focused checks and unresolved requirements. A passing local suite cannot close an outstanding acceptance gate.

P00–P02 are verified. Resume at P03 with `uv run python -m tools.verify --resume`, followed by `uv run python -m tools.brief P03`. The local checks now cover expiration, missing grants, binding ownership and a withdrawal denial. Continue with a configured OIDC provider and the end-to-end revocation and role matrix. See the [UI checklist](ui.md) for the current screens and gaps. Continue independent work in later phases. See [limitations](limitations.md) and [release](release.md) before using any non-fixture profile.

All phases through P39 have local work recorded. The source archive remains a candidate. Recheck the current dependency chain whenever code or models change.

## Local verification on 19 December 2026

The detached checkout at `fa46099` used a separate Compose project and fresh locked dependencies. The full local sweep through P39 exited successfully. All 51 registered command results across 40 local logs were successful. After the withdrawal test was added, the clean checkout at `0ab98e9` passed all 51 Python tests and the four P03 access cases. The frontend passed 5 Vitest and 24 Chromium cases. Schema regeneration produced no content diff. Typecheck, build, Python lint, formatting, typing, wheel and the three candidate image checks passed.

A separate CUDA browser test found the four-second cue and color change. The local speech probe matched 12 normalized words on one synthetic voice. The clock oracle exercised a synthetic 120-hour timeline. Real 120-hour source media and an approved production model manifest remain unavailable.

The live run passed P00–P02 and stopped at the open P03 criteria. Each of the base, plus and live rehearsals reported missing authorization evidence. The local model checks confirm file integrity and basic execution only. No release or remote deployment was performed.

The screen review used the recorded UI from main and the implementation branches listed in [the UI checklist](ui.md). Automated accessibility checks covered login, libraries, dashboard, intake, jobs, privacy, search, graph and review. The Impeccable source and live checks flagged the gradient wordmark. It was retained to match main. Live hover sampling covered 14 of 62 graph controls. These checks do not certify all states or assistive technology support.

## Branch integration on 20 December 2026

The [branch review and evidence record](branch-comparison.md) covers all 20 local and remote-tracking names and includes a per-source inventory and route index. The integrated code through `8a4a22f` passed 89 Python, 6 Vitest, 31 Chromium and 6 model-backed Chromium tests on disposable fixtures. The local studio has optional analysis at ingest, OCR, time-aligned ranking, source filters, two-step sequence search and track links in the graph. The [studio guide](ui.md) explains these controls. [Model measurements](models.md) distinguish cold from warm execution. The local result leaves the release decision and P03 dependency unchanged.

## 21 December 2026 · Two-plan reconciliation

This is a local engineering candidate on `complete-revamp`. The [implementation map](adr/0001-product-contract.md) and [branch inventory](branch-comparison.md) separate implemented paths from gaps. The latest revision is in the candidate manifest. The inventory pins a specific earlier revision for reproducibility.

- **User journeys.** Ingest generates chapters, events and representative timestamps for newly indexed video. Review can edit event boundaries and reset them. Search returns measured intervals with configurable context, displays provisional subtitle matches during ranking and plays a bounded clip. Track groups allow preview changes. Existing recordings were left untouched. A reviewed rebuild is needed for older indexes without chapters.
- **Measurements.** The [P22 receipt](receipts/P22.md) records a generated catalog of 100 recordings. List queries dropped from 204 statements to five with the same 95 eligible items. One run fell from 916.27 to 89.45 ms. The [P07 receipt](receipts/P07.md) records 15 execute calls for 2,049 multilingual cues compared with 6,147 before batching. The [P35 receipt](receipts/P35.md) records 24,000 mock vectors with identical output. Peak traced Python allocation went from 75.05 to 18.93 MB at a cost of 73.92 MB of temporary storage and staging time increasing from 0.41 to 0.95 seconds. None of these trials predicts full ingest throughput or search accuracy.
- **Local model evidence.** The NVIDIA RTX 4060 Laptop GPU suite on generated media passed all nine workflows before the progressive search and long audio changes. A silent recording with no subtitles returned the first blue frame at 4,000 ms. After the changes the fusion test was rerun. It found a clock and matching tone without a transcript match, verified both ranking reasons, played the clip, removed the recording and confirmed that its results disappeared. A generated 607-second recording with speech after minute ten exercised the updated Whisper path and returned two English cues. The [speech receipt](receipts/P11.md) records timings. Tamil recognition, code switching, speech attribution, challenging occlusions and calibration still require independent labels.
- **Regression checks.** All 246 Python, 22 Vitest and 57 isolated Chromium checks passed. P26, P37 and P07 browser checks also passed in the main checkout. The wheel installed in isolation, and lint, formatting, static types, schema generation and web production build passed.
- **Reproduction.** Use the [isolated setup](operations.md) and [model prerequisites](models.md). Run the following on disposable stores. The GPU suite uses installed offline providers. The ZIP contains the code, manifests and approved synthetic illustrations. Model files and personal recordings are excluded. Local Docker image IDs describe the machine inventory only.

```sh
uv run python -m tools.verify --resume
uv run python -m pytest -q
npm --prefix apps/web test
npm --prefix apps/web run build
npm --prefix apps/web run e2e
npm --prefix apps/web run e2e -- --config gpu/playwright.config.ts
uv run python -m tools.verify P39
uv run python -m tools.release
```

- **Rollback and next action.** Retain current policy and withdrawals, existing volumes and source files. Revert the affected code checkpoint in isolation and rebuild only permitted derived data. The earlier database restore does not cover all stores. No live purge, deployment or real-library qualification was performed. P00–P02 are verified. P03 through P39 remain open. The next engineering action is `uv run python -m tools.brief P03` and completion of the [identity and consent checks](receipts/P03.md) with an authorized identity administrator. Independent operator recovery, signed release artifacts, long-duration and live tests and the locked multilingual benchmark remain outstanding.
