# Release candidate rehearsal

**Decision remains hold.** The only exercised input is the generated, silent 14-second recording. A schedule of 720 cores tests arithmetic only. A clock test, a receipt supplied without independent review and a passing browser suite cannot qualify long video or streaming.

## Evidence still required

On an approved isolated installation bind the exact application images, schema, generation, processor manifests, hardware and scope to a signed decision. Require organization authentication, approved local inference and storage. Use one authorized continuous 120-hour recording with audio, variable cadence and representative resolution plus a separate short collection. Run simultaneous browsing, ingestion, live, graph, search, timeline, upload and refinement requests. Record memory, time, queue lag, coverage and bytes by stage. Compare uninterrupted work with a late interruption and restart. Manually inspect a quote and track near hour 100. Confirm accessibility, offline recovery, denial, export, withdrawal and purge independently.

Compare a locked authorized replay using `uv run python -m tools.canary baseline.json candidate.json`. Supply aggregate fields from `tools.canary.Replay` only. Both reports must identify the same replay. The comparator flags lower quality, increases in p99 latency, cost or bytes and any privacy, source, coverage, rollback or skipped-check failure. Treat its output as input to review. It never routes traffic.

For each of base, plus and live, check the separate aggregate receipt with `uv run python -m tools.rehearse --profile plus` substituting the applicable profile. The local default is `.local/rehearsals/<profile>.json`. Use the profile, duration_ms, synthetic flag, evidence flags in `qualify`, two ordered 720-element lists of per-core result digests named reference_cores and resumed_cores, and the baseline and candidate objects. Independently authenticate the underlying signed measurements and check the BUILD.md acceptance matrix. The tool checks report consistency only.

No eligible replay or authenticated approval is present. No private media, live service, production account or external endpoint was used.
