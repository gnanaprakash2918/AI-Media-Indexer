# Media indexer performance audit

## Local upload, indexing and sequence search

27 December 2026 · Windows · Local PostgreSQL and fixture storage · Baseline `588425f`

Local assembly now writes validated chunks straight to the reserved staging file. Inspection and preview generation read the immutable source in place, check its SHA-256 and verify the file version before accepting the result. Together these operations avoid three full-length temporary writes per upload. The durable original and playback copy remain separate. Remote objects still use a version-checked download.

| Operation | Median ms before / after | Runs/s before / after | Peak Python KiB before / after | Temporary source writes before / after |
|---|---:|---:|---:|---:|
| Assemble 16 local chunks | 337.57 / 241.79 | 2.96 / 4.14 | 8,211.7 / 8,212.4 | 64 MiB / 0 |
| Inspect audio with ffprobe | 230.42 / 163.49 | 4.34 / 6.12 | 8,212.2 / 266.3 | 64 MiB / 0 |
| Prepare preview with supplied subtitles | 1,162.83 / 1,104.19 | 0.86 / 0.91 | 8,212.7 / 272.2 | 64 MiB / 0 |
| Read current text and versions for rebuild | 703.79 / 240.73 | 1.42 / 4.15 | 4,174.1 / 4,184.8 | 0 / 0 |
| Read subtitles for sequence search | 450.12 / 253.93 | 2.22 / 3.94 | 2,211.8 / 2,282.8 | 0 / 0 |
| Count searchable evidence for one revision | 571.98 / 149.73 | 1.75 / 6.68 | 80.7 / 92.4 | 0 / 0 |

Each pair alternated order on the same inputs. One warmup preceded seven timed calls per implementation and a separate traced call. The upload used 16 generated 4 MiB chunks. Inspection and preview used a WAV with 64 MiB of stereo PCM and one generated subtitle. Preview timing includes hashing the output and excludes publication. Source and preview bytes, stream metadata, cues, ordered results, edit versions and counts matched. No private media or model inference was involved.

The database comparison used the `search_catalog` fixture and `add_cues` from [the pipeline tests](../tests/test_p35_pipeline.py) in one rolled-back transaction. One recording had 12,000 cues with two successive edits on every hundredth cue. Checking the current revision once per statement and reading text and version from the same indexed correction reduced rebuild work. Sequence search checks which targets have edits before looking up the latest text. A trial joining all latest edits caused PostgreSQL to sort them 12,000 times on this fixture, so that approach was discarded.

These are individual operations. The sequence measurement excludes matching and ranking. The small increases in Python memory for database reads include a bounded 512-row streaming batch. Process memory, database memory, large correction histories, concurrent work, GPU workloads and sustained 6-hour and 120-hour runs remain unmeasured. Recheck correctness with `uv run python -m tools.verify P35`.

## Earlier ranking and vector measurements

26 December 2026 · Local fixture profile · Baseline `3ff1359` · Python candidate `92c1330`

For 100 face turns, 100 voice turns and 100 matching captions, the ranking step fell from **15.94 ms to 2.47 ms**. Fetching and scoring 6,000 frame vectors from PostgreSQL still took **226 ms**. The largest gains came from stress tests that repeatedly compared disjoint intervals or reassigned duplicate predictions. These tests exercise different stages and their speedups cannot be added together.

## Paired measurements

All eight serialized result hashes matched byte for byte, including order, IDs, intervals, scores and evaluation errors where applicable. The first three rows include the complete ranking function or the SQL read. The remaining rows isolate computation. The two large interval tests exceed the usual 100-result cap per channel.

| Workload | Before ms | After ms | Speedup | Runs/s before / after | Peak Python KiB before / after | Output bytes, both |
|---|---:|---:|---:|---:|---:|---:|
| Rank 100 object and 100 sound events | 3.08 | 2.48 | 1.24× | 324.29 / 403.00 | 169.5 / 169.7 | 4,492 |
| Rank 100 named pairs with captions | 15.94 | 2.47 | 6.45× | 62.75 / 404.45 | 199.3 / 213.7 | 5,168 |
| Read and score 500 database rows, 6,000 vectors | 303.67 | 225.97 | 1.34× | 3.29 / 4.43 | 2,596.6 / 3,186.1 | 181,078 |
| Build the hierarchy for 6,000 high-change frames | 1,298.29 | 241.43 | 5.38× | 0.77 / 4.14 | 4,881.4 / 4,880.7 | 3,803,534 |
| Group 6,000 unanchored events | 1,205.57 | 26.38 | 45.69× | 0.83 / 37.90 | 2,165.9 / 2,224.3 | 681,441 |
| Match 1,000 named pairs to 1,000 captions | 1,052.61 | 8.37 | 125.69× | 0.95 / 119.41 | 168.3 / 393.4 | 295,699 |
| Score 64 overlapping labels repeated eight times | 2,088.37 | 89.57 | 23.32× | 0.48 / 11.16 | 3,172.0 / 3,175.8 | 737 |
| Score 4,096 distinct labels and hits | 101.57 | 70.85 | 1.43× | 9.85 / 14.11 | 2,781.7 / 2,750.6 | 41,042 |

**Method.** Windows, Ryzen 7 7435HS, Python 3.12.16 and the same locked environment. Each revision ran in a separate interpreter, baseline first. Each workload used one warmup followed by five timed runs, or nine for SQL. The table reports wall-clock medians and their reciprocals. A separate replay measured peak traced allocations. Input construction, initialization, garbage collection before each run, serialization and hashing fall outside timing. The peak excludes inputs, process-wide memory, native decoder buffers, PostgreSQL and VRAM. Output bytes are compact JSON for the comparison. No stored schema or representation changed. The 6,000 vectors occupied the same 18,432,000 raw bytes on each side.

The SQL test uses an uncommitted synthetic tenant in an isolated local PostgreSQL 17 instance. It includes streaming, validation and exact dot products after source selection. It excludes query encoding, authorization and HTTP transmission. The CPU tests use generated evidence directly. The chapter input deliberately stresses hard changes with independent normalized vectors at five samples per second. Ordinary footage may cross that threshold much less often. Timings are local observations with small samples. They do not establish production latency percentiles or relevance.

## Where the time went

[Open the paired flame graphs](performance.svg) and hover over a block to see its stack and inclusive sample count. Each panel uses its own width scale. Three identical passes at 300 Hz yielded 4,865 baseline and 530 candidate samples inside the replay loop. Startup, setup, SQL, memory tracing and GPU work are excluded. Tiny paths can receive zero samples. Use the separate timer for comparisons.

| Finding | Change and cost |
|---|---|
| Dense evaluation spent 1,834 baseline samples in assignment. | Each failed search proves a set of labels cannot reach a free target at that threshold. Later hits skip those sets. A free first choice needs no queue. Candidate edges still occupy memory. |
| Isolated-event grouping repeatedly copied pending events. | Admit intervals once as the end time advances. A heap per channel preserves the earliest eligible observation and stable ties. Very small lists can pay several microseconds of extra setup. |
| Named search tested every voice against every face and rescanned matching captions. | Binary search handles ordered endpoints. Nested or unordered intervals use subtree end times and restore the original evidence order. The 1,000-pair index cost about 225 KiB extra. Dense matches still require emitting every overlap. |
| Adaptive medians occupied 767 samples even when a hard cut was guaranteed. | Skip both median sorts for definite cuts and retain every distance in the history. Stable ID generation and vector checks now account for a larger share of the remaining work. |
| Frame reads validated 500 matrices individually. | Validate byte counts per row before packing at most eight rows, then score slices with the original shapes. Validation calls fell from 500 to 63. Peak traced allocation rose by about 590 KiB. No precision, sampling or retrieval limits changed. |

In a separate eight-round SQL experiment, alternating the order of all variants gave medians of 284.55 ms for individual rows and 233.73, 220.08 and 215.77 ms for groups of four, eight and sixteen. Eight rows saved about 598,000 peak traced bytes versus sixteen for a 4.31 ms difference. Each variant returned the same 6,000 scores.

Three warm `EXPLAIN (ANALYZE, BUFFERS)` checks found a single ordered index scan of 500 rows, 35 shared buffer hits, zero shared reads and no sort. Executor time was 0.385–0.499 ms. This plan does not measure transmission of the 18.4 MB payload or client work. A separate baseline Python profile spent 88 ms inside vector validation and 100 ms waiting for Windows I/O completions during a 352 ms instrumented call. Neither timing should be subtracted from the uninstrumented medians.

### Warm frame search with the local encoder

The frame-search handler fell from **344.13 to 299.28 ms** across eight alternating pairs. This check included the actual query encoder, active generation, review decisions, SQL read, ranking and explanations. It called `find_frames` with a fixture principal directly, excluding login, HTTP and browser rendering.

The control used the 14 frame vectors from the generated black-to-blue clip, repeated at one-second intervals to 6,000 ticks in 500 batches. The test switched only `visual_batch` between the two revisions in one rolled-back transaction, after one warmup each. Both methods returned the same 24 results in the same order with identical scores and explanations. Every selected tick fell in a blue interval. Withdrawing the recording's search review reduced the frame count and results to zero in both versions. Repetition tests the read path and cannot establish performance on diverse footage.

## Opening Search in Chromium

The median time from clicking Search on the Dashboard to a visible search box dropped from **427.75 ms to 253.75 ms** (1.69×). The previous workspace remounted the React Suspense boundary for every history entry. Dashboard and Search now share that boundary inside one library's access scope. The authorized Dashboard can remain interactive until Search loads. An access check still hides it immediately.

Sharing one boundary across every route initially let clicks reach similarly named controls on the previous screen. Layout restoration after Ingest and voice filtering after leaving People both failed. Other route changes now replace the old pane during loading. Two unit tests hold the destination module open to exercise access checks and stale controls. Both affected Chromium cases passed three consecutive reruns with unchanged assertions.

Two production bundles used the same loopback API and isolated synthetic library. After one warmup per build, eight pairs ran in alternating order with a fresh 1280 × 840 Chromium context for every visit, alongside the regression suite. From Recordings, the probe marked the instant before clicking the Search link, checked the search box on each animation frame with `checkVisibility({opacityProperty: true})` and verified its accessible name. Ranges were 408.9–445.2 ms before and 216.2–386.1 ms after. First contentful paint medians were 178 and 174 ms. The entry chunk changed from 103.46 to 103.51 kB compressed. No browser heap comparison was captured. This measures opening the form, excluding query execution.

## Other local controls

- A generated 1080p minute produced 245 selected frames. Sampling took 2.759 s and a separate scene scan took 2.487 s. Combined cold caption and frame encoding on the RTX 4060 Laptop GPU took 20.145 s and produced 949,248 vector bytes. A 32-second red/blue control retrieved the correct 16,000 ms tick. The first image/text query pair took 14.469 s after stopping the provider, then 80 and 32 ms warm. Cold model startup remains a user-visible cost. Weight integrity checks, model residency and job isolation stay in place.
- A separate cold process under concurrent browser load spent 8.50 s and 3.02 s opening the two ONNX sessions and 1.17 s and 2.96 s checking their files. The next two calls took 20 and 33 ms. The provider still verifies artifacts on load, expires after five idle seconds and releases models at job completion. Longer residency would compete with other GPU workloads.
- The existing 8,192-vector scoring control retained the same top 20 with maximum difference below 0.00000005. Its scalar and matrix medians were 784.56 and 36.18 ms. The 24,000-frame staging control matched both replays, reducing the traced peak from 75.05 to 18.93 MB while using 73.92 MB of spool space and increasing runtime from 0.287 to 0.577 s. These are comparisons of existing strategies, separate from this revision's gains.
- Clock scheduling covered six and 120 hours with 4,320 and 86,400 guard ticks. The base run stopped at the missing approved speech manifest. Sustained decoding, storage growth, fairness, queue age, live ingestion, concurrent tenants, full GPU utilization, vector-service traffic and independent multilingual quality remain unqualified. P03 live identity and withdrawal checks remain open.

## Reproduce on Windows

Use the repository environment and an isolated loopback fixture database migrated to head for the SQL probe. Choose a fresh output directory and trusted baseline. The same harness loads application code from the archive and the current checkout. A mismatch in any replay or paired digest fails the command.

```powershell
$d = Join-Path $PWD ".local/audit-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path "$d/base" | Out-Null
git archive --format=tar --output="$d/base.tar" 3ff1359 src eval
tar -xf "$d/base.tar" -C "$d/base"
uv run python -m tools.profile --source "$d/base" --out "$d/before.json"
uv run python -m tools.profile --compare "$d/before.json" --out "$d/after.json"
uv run python -m tools.profile --postgres --rounds 9 --source "$d/base" --out "$d/db-before.json"
uv run python -m tools.profile --postgres --rounds 9 --compare "$d/db-before.json" --out "$d/db-after.json"
```

The Windows virtual environment launcher spawns a child. Target the underlying interpreter directly for stack sampling. Raw recordings may contain machine paths and should stay local.

```powershell
$py = uv run python -c "import sys; print(sys._base_executable)"
$prior = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$PWD/.venv/Lib/site-packages;$PWD/src"
    uvx py-spy@0.4.4 record --rate 300 --nolineno --format raw -o "$d/before.folded" -- $py -m tools.profile --source "$d/base" --replay --rounds 3
    uvx py-spy@0.4.4 record --rate 300 --nolineno --format raw -o "$d/after.folded" -- $py -m tools.profile --replay --rounds 3
} finally {
    $env:PYTHONPATH = $prior
}
uv run python -m tools.flamegraph "$d/before.folded" "$d/after.folded" "$d/comparison.svg"
```

The independent controls use `uv run python -m tools.score_bench`, `tools.stage_bench`, `tools.bench --profile fixture --hours 6 120`, `tools.index_bench --gpu` and `tools.fusion_bench`. The last two require the configured local encoders.
