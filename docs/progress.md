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
