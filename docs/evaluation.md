# Evaluation

The [timestamp recall study](occurrence-recall.md) measures separate appearances retrieved by Fast search, including short returns, overlapping labels and long shots. It also covers sampling, long subtitles and result grouping.

The [grounded search comparison](rag-research.md) measures caption recall, citation accuracy, missed answers, false answers on insufficient evidence, retrieval cost and a streaming BM25 stress test.

The [search relevance comparison](search-relevance.md) measures first results, missed captions, false matches and conflicting speech and visual evidence. It includes local replay commands and the cost of grading terms before a page is selected.

The [performance audit](performance-audit.md) compares indexing, retrieval and temporal scoring with the same generated inputs. It includes [before and after CPU flame graphs](performance.svg), output checks, timings and memory costs.

The [hybrid retrieval comparison](hybrid-retrieval.md) traces the index and search paths, compares the design with HAVEN, VideoRAG and VideoTree, and measures distinct occurrences proposed for review under a fixed budget.

Use recording groups for splits, keeping edits, extracts and dubs together. Freeze reviewed labels in a private test environment. Supply the truth and prediction JSONL fields specified in BUILD.md. Run `uv run python -m eval.score --truth eval/locked.jsonl --predictions .local/candidate.jsonl` and `uv run python -m eval.compare --truth eval/locked.jsonl --baseline .local/baseline.jsonl --candidate .local/candidate.jsonl`. The paired comparison weights each original recording equally and resamples groups with replacement.

The local test covers duplicate hits, missing IDs, wrong-video ranking and abstentions. A second reviewer, 500 held-out questions, per-language reports, verified claims and latency measurements remain required for qualification. No language or model quality is certified.

## Local clip retrieval comparison

On 22 December 2026, the [local clip benchmark](models.md#local-video-clip-embeddings)
encoded 145 overlapping windows from one reviewed recording on an 8 GB RTX
4060 Laptop GPU. One user-labelled action supplied a positive time and an
unrelated time. Each rank below is the position of the first window containing
that time. Both models also retrieved the correct colour and shape in four
synthetic controls. The controls use static images and measure no motion.

| Model | Positive rank | Unrelated rank | Encoding after warm-up | Cold batch of 3 queries |
| --- | ---: | ---: | ---: | ---: |
| EmbeddingGemma 2 | 1 | 70 | 77.20 s | 20.88 s |
| Qwen3-VL-Embedding-2B | 1 | 63 | 58.09 s | 25.80 s |

The independent frame search already ranked the requested action first.
Combining it with captions originally ranked it second. The updated fast
ranking compares each similarity with its own channel median and restored
first place. Both clip encoders retrieved the same positive interval.
The local comparison used 768 components from each encoder in separate
spaces. Raw similarities across these models have different scales.

The Qwen3-VL reranker scored the positive interval at 0.524 and a different,
unlabelled interval at 0.530. Both passed its yes-over-no test. The revised
ordering uses 90% of the verdict score and 10% of the reciprocal square root
of retrieval rank after gating. Neither encoder's shortlist produced an
accepted result for an implausible control or a second unconfirmed query.
This experiment guided tuning. Independent accuracy, false-positive rates
and optimal thresholds still require a labelled, held-out collection.

## Checking the Ask AI evidence selector

Run `uv run python -m eval.grounding` from the checkout with local owner mode, local retrieval and the [verified model](models.md#ask-ai-and-corrective-retrieval). This uses the real selector and verifier with fixed public sentences and generated images. It makes no API or library requests. One process stays warm for these eight packets. Only the first includes model startup. Use the GPU browser suite for playback, retrieval, permission and end-to-end checks.

The [20 December synthetic runs](receipts/ask-synthetic-v1.json) compare the same cases, checkpoint and RTX 4060 Laptop GPU. An answer passes only with the correct source and full cue, or the expected color with its correct frame. Cases that require abstention pass only when the model supplies no supported answer. Invalid outputs fail even on those cases.

| Cases | Before the citation fix | After the citation fix |
| --- | ---: | ---: |
| English positive captions | 1 / 2 | 2 / 2 |
| English missing price and misleading instruction | 2 / 2 | 2 / 2 |
| English positive image and absent object | 2 / 2 | 2 / 2 |
| Spanish positive caption | 1 / 1 | 1 / 1 |
| Tamil positive caption | 1 / 1 | 1 / 1 |
| All fixed packets | 7 / 8 | 8 / 8 |

The ferry departure sentence was copied exactly but attached to the museum source. The earlier server withheld the answer. The revised server can locate a unique exact full cue when the proposed ID belongs to the packet, and checks the citation again. The model cannot substitute an unknown ID, guess between duplicate cues, move a visual claim, or use a partial quotation for this repair.

These cases helped develop the change. They do not estimate accuracy on unseen data or establish a language-specific success rate. The test supplies the evidence directly. It cannot measure recall across an index or the duration of a complete search. The corrected run took 24.67 seconds for the first packet and 0.78 to 6.64 seconds per subsequent packet. The API starts a separate worker for each question.

## Auditing result scores

In All media, Accurate can run the local agent directly in the search request. A verified answer cites one clip. Scene descriptions and two-person actions can return several independently verified clips. Recording selection and subtitle language apply to the original and corrective searches. The API rechecks access before delivery and strips internal evidence handles.

For scene descriptions, Accurate starts with Fast’s combined ranking and optional comparison of close frames. The [event planner](hybrid-retrieval.md) selects the review sequence. Each scene needs its own positive description and verification against the original request. A caption or label alone cannot establish a visual match. The default review budget is three candidates per pass, with one corrective search if nothing passes. A successful check skips further samples in the same known event. A later timeout preserves completed checks subject to final reauthorization.

When there is a verified visual answer, `agent.items` contains independently confirmed clips with the citation first. Unchecked frames and explicit rejections are retained in `agent.alternatives`, within the same total page limit. When no clip passes, unverified suggestions remain in `items` and declined frames stay in `alternatives`. The model’s rejection applies only to the inspected frame in that recording. When every frame was declined, the review list remains playable. If verification was unavailable, suggestions stay unverified. Ask AI still stops at one answer.

On 25 December 2026 a local API check indexed a generated 20-second video with four successive five-second color fields. For a blue-screen description with optional reranking disabled, Fast returned samples at 0, 4, 10, 14 and 18 seconds. Accurate checked three scenes and confirmed the two blue ones at 0 and 10 seconds. It separated the two unchecked samples and the rejected green frame at 18 seconds. Fast took 12.2 seconds and Accurate took 43.7 seconds in this single sequential run. This demonstrates the result contract on simple colors. Measuring real action precision and typical latency requires independently labeled recordings and repeated trials.

Exact quotations, measurements, track lookups, known single labels and simple co-appearance retain their structured paths. Voice plus face compound queries with a subtitle language keep their deterministic scoped lookup. The preset applies to All media with either the library or one recording selected. Tests cover successful correction, rejected follow-up evidence, unavailable data, and safe serialization. Measure latency separately for cold and warm generation. The preset name does not establish an accuracy rate.

Each Search or Ask AI result carries an `explanation` built from the authorized retrieval record. The API includes the metric, score, evidence level, reason code, raw signals and ranked list positions. It omits model prompts and internal deliberation. A score never overrides access, a hard filter or an unsuccessful verification.

| Metric | How to reproduce it |
| --- | --- |
| Filter | A returned caption or track satisfied the filter, so it receives one point. Detector scores are separate. |
| Similarity | The image or text encoder's cosine similarity ranges from −1 to 1. Compare within the same model and query. |
| Fusion | Sum `weight / (60 + rank)` over contributing lists. Positions start at one. Two full votes at positions 1 and 2 score about 0.03252. |
| Sequence | Add the two step scores after testing order, recording and gap. A deterministic step contributes 1. A visual step contributes its similarity. |

Ask AI can fuse multiple stages. The displayed contributions reproduce the outermost ranking. On the first pass they identify the combined, lexical and frame lists. After correction they show the original and revised lists. Raw channel ranks refer to the underlying retrieval pass. Each source contributes at most once per list. The UI rounds numbers only for display. Ask AI keeps the cited source with its answer and sorts the other candidates by confidence.

Search prioritizes stronger evidence before truncating the fused shortlist and after the second scoring pass. Channel and recording diversity apply within a confidence level. The browser uses descending confidence across result types and breaks ties within each list using comparable scores. Equal scores preserve the supplied order. A numerically larger similarity or fusion score cannot move a lower-confidence result above a higher-confidence result.

Confidence is an ordinal evidence rubric from `src/indexer/search/explain.py`. It is independent of the numerical rank. A declined source receives 0. Retrieval alone receives at most 1, including a result found only on retry. A matching text, track or ordering constraint can receive 2. An exact caption, a current adjacent line or a cited answer that passed the original source check receives 3. The level applies only to the stated match. It provides no estimate of identity, ASR fidelity or probability of correctness. The tests in `tests/test_p22_agent.py` exercise duplicate votes, missing checks, corrections, rejections and separate detector scores.

### Motion with a reviewed face label

For a single visual action in All media, the search uses the exact reviewed face label if available. A single first name can expand to one unique reviewed label within the authorized selection. If several labels share that name, use the full label or select a recording. Bare name searches and speech requests keep their existing matching rules.

Fast ranks frames inside matching appearances using the action wording. Accurate and Ask AI can check a motion candidate using three time-ordered views inside its appearance, including the indexed match. Each view needs a measured box for the same face fragment within 1.2 seconds of the match. Only the scene description and marked pictures reach the verifier. A missing observation prevents confirmation, and a retry cannot drop the face condition.

An exit can start before the first visible face. For an English exit description without a caption or language constraint, the search also considers the five seconds before a new appearance. It uses the strongest tenth of the original indexed frames per recording, keeping at least five candidates when available and discarding nonpositive scores. At least three samples must span a second, with gaps of at most a second up to the face observation. The label must repeat within a second. The preview uses the highest scoring interior sample so the clip shows context on both sides.

These suggestions appear separately above direct results in Fast and Accurate. Search rechecks the current label and detections before delivery. The first sample marks a playback starting point. It does not establish the actual onset or who performed the action. Cuts can separate nearby activity, and short or sparsely sampled actions can be missed. The time and ranking thresholds are development heuristics.

### Two reviewed faces in one scene

All media also recognizes two full names joined by “and” or “&” without an action. For two lowercase single words, one matching reviewed face label in scope triggers the shared-frame requirement. Add “together” to make it explicit even when neither label is available. Each whole first word can expand to exactly one current reviewed face label across the authorized recording selection. Exact labels remain valid. Ambiguous first names cannot expand, even if only one candidate overlaps the other person. Both labels stay fixed across corrective retrieval. A repeated conjunction splitting the first of two two-word names is normalized only to a candidate. Both complete labels and a shared detection must still match. These English heuristics can confuse an ordinary noun phrase with a name. Use the transcript filter for mentions or the frame search for descriptions.

For a request such as “River and Sam performing a dance”, Fast search and Ask AI in All media require two exact, case-insensitive, reviewed face labels in the same authorized recording. The query joins actual face detections on their presentation timestamp and time base and ranks all eligible action intervals before applying the result limit. Plain two-label lookups retain their 100-interval limit. A voice, a caption mention, a nearby frame or overlapping track extents alone cannot satisfy the request. Only shared sample times with an indexed image and positive similarity to the action can rank. Missing detections and sparse visual indexing can hide real matches. The action remains a suggestion at evidence level 1. The labels are filters with zero ranking weight. Searching for the pair “together” without an action requires co-observation alone and uses level 2.

Fast and Accurate separate a shared activity from the names before resolving either label. For “River and Sam kissing each other”, the image encoder receives “kissing each other”. Accurate can then check the activity using three nearby observations of both people. Less common English verbs ending in “ing” need a following description to be recognized this way, so “Sam Fleming” stays intact.

If the action boundary is unclear, a single scoped label lookup checks both leading words. The longest matching reviewed label takes precedence. For example, in “River and Sam open gifts while standing by a tree”, both activities stay in the scene description. A first name with several possible completions stays unresolved. These are English parsing heuristics and unusual names or sentence structures can still require rewording.

The synthetic regression in `tests/test_p22_tracks.py` checks a high-scoring distractor during a detection gap, repeated appearances, an exclusive end, unavailable visual scoring, edited labels and scope restrictions. It measures filter correctness. Estimating real-world precision and recall still requires authorized clips with independently reviewed labels and action intervals.

Results do not include moments with no positive signal. A constrained caption and frame query also requires a positive frame score. Ask AI stops at one supported answer. Main Accurate search can check up to nine eligible two-person clips per pass within its existing time budget. It loads the measured face observations for the shortlist in one scoped query. Each clip needs its own description and verification. A successful pass stops further retrieval. Rejected or unchecked clips cannot inherit a successful check. If a later check times out, completed checks still require a fresh permission and source check. When no check can run, candidates remain suggestions.

For one or two reviewed labels, action retrieval considers all eligible appearances and keeps positive peaks at least three seconds apart inside each matching window. A required voice or caption narrows the window. An optional voice turn cannot hide the rest of an appearance. The midpoint between neighboring peaks separates their playback intervals. A zero-weight label filter cannot promote its earliest occurrence during shortlist selection. With the reranker switched off, the API keeps first-pass fusion and skips caption rescoring, visual facet balancing and the optional Fast frame comparison. The Accurate verifier and corrective search remain independent of that setting.

Visual search selects positive frames in score order with at least four seconds between samples in the same recording. The visual panel can return up to 24 frames even from one recording. For a visual request during a literal caption, both presets check authorized caption overlaps before limiting the ranked list. For example, a strong frame during the 33rd occurrence can outrank all earlier occurrences.

**Nearby scenes to review** is a separate list of up to 15 non-overlapping suggestions ordered by the original visual score. It never supplies a citation, identity claim or verified result. For a two-person action without a caption or language filter, the search checks the top tenth of the original frame ranking per recording (at least five frames if available). Each two-person suggestion requires positive similarity, two current reviewed labels and a measured joint observation in that recording. Search rechecks permissions and detections before delivery.

- A shared observation within three seconds qualifies if the two labels also bracket the proposed frame within a total gap of 500 ms.
- When the labels appear separately, both must be measured at least twice, with each repeat within one second. The inner observations must bracket at least two top-ranked frames within a gap of at most two seconds. The result shows separate label times. A cut or change of subject can occur within this gap.

For “River and Sam waving while the subtitles say ‘Three trains’”, use double quotes around the exact spoken phrase. The caption, both reviewed face tracks and the selected image must overlap. During generation the model sees the visual request and marked frames. The server separately rechecks the caption text, revision and interval. A caption does not establish who spoke.

Main search can encode visual descriptions of up to 420 characters, including the scene in a combined caption request. It batches spans of up to 160 characters and averages their embeddings before scanning the authorized frame index once. Verification still uses the full scene. The limits on ordinary similarity requests remain in place.

Ask AI can check a two-person visual request with the local vision-language model. It draws both face boxes on the same source frames. Motion requires three ordered shared observations within 1.2 seconds of the ranked tick. Static appearance checks use the ranked frame. An independent prompt checks the proposed description against the original scene. Only a supported description can be cited. Neither the prompt nor a retry may assign the names. A single corrective pass may change the visual search terms, with the recording, both reviewed labels and the original verification target held fixed. If the verifier is unavailable or there are too few samples, candidates remain available without a generated answer.

### Query-dependent fusion

The initial media ranking extracts visual, speech, screen text and sound clauses. When a visual predicate is present, object and mask matches have weight 0.55 because a matching object alone cannot prove an activity. Ask AI combines the fused list with direct caption and frame lists using weighted reciprocal rank. Combined and explicitly requested lists receive weight 1, supporting lists 0.35. Unclassified queries retain equal weights. A retry contributes 0.65 and reserves up to three slots for unseen evidence. Only the original request determines whether an answer passes verification. These weights are heuristics pending comparison on a held-out labeled set.

## Detector timing smoke check

Run `uv run python -m tools.event_bench` with the local tracking tools installed. It generates a 14-second video in a temporary directory with a clock visible during [2, 8) seconds and a 750 Hz tone during [4, 10) seconds. The background outside those intervals is black or silent. It runs the same local model processes and interval validation as the worker. The overlap metric intersects the estimated clock and tone intervals. It measures time coverage independently of the retrieval ranking. Duplicate windows count once.

| Expected interval | Fixed windows, ms covered | Windows aligned to audio, ms covered | Expected duration, ms | Extra time for the requested label, ms |
| --- | ---: | ---: | ---: | ---: |
| Clock | 5840 | 5840 | 6000 | 0 |
| Sine wave | 4500 | 4500 | 6000 | 0 |
| Clock and sine wave | 3340 | 3840 | 4000 | 0 |

Both runs used the same FP32 Zipformer Small and YOLOX-S revisions, thresholds, AAC audio and H.264 video. Aligning the audio windows recovered the beginning of the tone. The classifier returned a beep label near the end. The last 1.5 seconds therefore did not qualify for the exact sine wave label. The 160 ms clock gap comes from the interval between the last measured frame and the cut. The overlap figure applies to this one generated example. It cannot establish category accuracy, language quality or reliability on other recordings.

The browser test in `apps/web/gpu/fusion.spec.ts` separately checks a seven-second clock and tone with unrelated subtitles through upload, review, six analysis jobs, search, ranking details, playback and deletion.

## Local second-pass ranking

Install with `uv run python -m tools.weights fetch reranker` alongside the local encoders. The pinned [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) runs quantized ONNX on CPU. The model and tokenizer occupy 23,912,112 bytes. No new indexing pass is needed. The model process verifies both files, receives at most 20 different passages per request, and retains weights between queries. Search terms and excerpts stay local.

All media uses English cues to identify visual actions, speech, sound and screen text. For “holding a cup while talking about trains and the sign reads EXIT”, the frame encoder receives “holding a cup”, the caption models receive “trains” and OCR looks for “EXIT”. The full query still drives literal lookup and reviewed name matching. Standalone similarity requests retain the 160-character limit. Quoted phrases, track filters and paired constraints keep their separate rules.

After permission checks and timing alignment, requested channels have weight 1 and supporting channels 0.35. Supporting labels and mentions alone count as suggestions. Unrecognized queries and searches without positive evidence in any requested channel use unit weights. A caption contributes once at its better lexical or embedding rank. Nonpositive signals contribute zero. These weights are heuristics pending evaluation on representative recordings.

The second pass scores at most 20 candidates. Each positive channel contributes its weight divided by the square root of its rank. The caption channel also uses term coverage and blends in 80% clipped MiniLM relevance when available. Only caption text enters MiniLM. OCR, object, sound, face, voice, mask and frame evidence each retain their own contribution. Explicit non-English tags and non-ASCII letters skip this English model. Untagged Latin-script text can be ambiguous. Inputs are bounded at 420 query characters, 1,024 passage characters and 256 tokens per pair. Missing weights, runtime errors and the two-second timeout use measured signals alone.

The normalized fusion score contributes 30%, the strongest channel 50% and the remaining independent channels share 20% across the window. Missing channels contribute zero. For suggestions with at least four frame and four caption scores in the window, 35% of the final score measures the strongest weighted lift above the median within its own channel. This applies with or without MiniLM. A mixed shortlist reserves room for a silent frame when possible. Joint queries retain their separate 70% fusion and 30% weakest visual facet scoring. Ask AI may merge or reject these results.

Run `uv run python -m tools.rerank_bench` with local retrieval enabled on the fixture profile. On 23 December 2026 the intended silent frame ranked first in 6/6 constructed cases, up from 0/6 with the old neural path. The captioned variants stayed at 6/6 and all eight English answer pairs ranked correctly. Ten warm 20-passage calls on the development computer had a median of 72.04 ms and maximum of 83.03 ms. The cold two-passage call took 816.43 ms. These cases use invented frame and caption embedding scores with the installed text reranker. They measure neither end-to-end latency nor accuracy on real recordings.

## Multimodal comparison in Fast search

When the local [Qwen3-VL-Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) is installed, All media can compare two to four leading results on one confidence level within 0.18 points of the leader. Each needs a positive indexed frame. The comparison stops at the first ineligible result. Exact, constrained, channel-filtered, shortened and speech-only or sound-only searches retain the initial order. This step requires no new index.

The first pass compares the exact sampled images against the visual clause. The second compares each image together with its available caption, OCR, object and sound labels against the whole query. The model sees sound labels and speech transcripts. It receives no raw audio or face, voice or mask labels. Those track matches keep their separate ranking contributions. A purely visual query gives the image score 80% weight, an unclassified query gives it 65% and a mixed or screen-text query gives it 50%. The rest comes from joint relevance. Scores above 0.5 can add up to 0.18 points, using 40% of the difference above the lowest blended score after a 0.06 margin. This heuristic cannot increase confidence or declare a verified match.

Run `uv run python -m tools.multimodal_bench` with the local CUDA environment. On 23 December 2026, four generated colour queries on an RTX 4060 Laptop GPU went from 0/4 to 4/4 first-place matches. Each test started with a wrong-colour frame whose invented caption named the requested square. The target was fourth. Comparing four images twice took 27.16 seconds cold and a median of 0.54 seconds over three warm calls. These development cases exclude retrieval, video decode, network and authorization. Harder real motion, audio, language and conflicting-evidence cases need independent review.

## Timing and all occurrences

Run `uv run python -m eval.report --truth eval/locked.jsonl --predictions .local/candidate.jsonl` alongside the paired comparison above. Pass exact evidence boundaries in integer milliseconds, before adding playback context. Provide all ranked hits for exhaustive queries. The report groups by truth locale, exact modality combination and optional intent. Missing fields go in an unknown bucket. Include `elapsed_ms` on failures as well as successes. Latency and error percentiles use the nearest rank and report their sample counts. An empty distribution has null percentiles.

Temporal intersection over union compares half-open spans in the same video revision. At each rank, one answer can claim one occurrence. Earlier assignments can move so that the matching has maximum cardinality at every prefix. Duplicate predictions cost precision. Identical gold spans for a query are rejected. For each threshold from 0.50 through 0.95 in 0.05 increments, average precision sums precision at ranks gaining a match and divides by the full positive count. The report averages over positive queries. Failed and abstained positives score zero. `eval.compare` includes paired deltas for these scores.

Precision, recall and F1 pool all occurrence counts at 0.50, including extra hits on negative queries. Onset and exit errors in milliseconds apply to matched occurrences only. Always read these beside missed, extra, partial, failed and missing-channel counts. Negative queries are scored separately for abstention. Wrong-video rate refers to the first hit on positive queries. These metrics test temporal retrieval. Identity correctness, claim support and coverage for negative answers require separate labels and review.

## Indexing speed

On 22 December 2026, two runs per version compared the worker at `203b340` with the optimized worker on Windows with an RTX 4060 Laptop GPU. Each used the same generated minute of 1920 × 1080 H.264 at 30 fps and 48 generated captions. Other work was active on this machine. These are mean elapsed times for individual stages. The combined measurement includes sampling, so the rows overlap.

| Measurement | Before | After | Output comparison |
| --- | ---: | ---: | --- |
| Decode and sample | 15.903 s | 2.294 s | All 245 images, cut flags and timestamps identical |
| Separate scene scan | 10.884 s | 2.298 s | Identical spans and source ticks |
| Caption and frame indexing with cold model processes | 34.454 s | 12.918 s | All 293 vectors, their order, frame times and cuts identical |
| Vector payload | 949,248 bytes | 949,248 bytes | Same precision and dimensions |
| Peak traced Python allocations across these stages | 13,409,102 bytes | 13,262,407 bytes | Maximum of two runs |

Run `uv run python -m tools.index_bench --gpu` with the installed local encoders. Omit `--gpu` for sampling and scene measurements alone. Sequential video passes use up to four decoder threads and reuse scaling contexts. The cold run starts with the caption encoder. The worker releases it before loading the visual model in the same process, skipping the unused question encoder. The previous worker started a second process. Both check authorization at stage and batch boundaries during normal indexing. The benchmark uses a generated file without library access.

### Object detection

Run `.local/people/Scripts/python.exe -m tools.object_bench` with the pinned weights. One paired run on 81 variations of a drawn clock gave the following results. Both runs detected the same classes and counts in every image. The maximum normalized box coordinate difference was 2.93 × 10⁻⁷ or less and the maximum score difference was under 10⁻⁶.

| Measurement | OpenCV CPU | ONNX Runtime CUDA |
| --- | ---: | ---: |
| First image including model initialization | 0.601 s | 1.876 s |
| All 81 images including initialization | 32.196 s | 3.651 s |
| Peak traced Python allocations | 10,871,172 bytes | 9,409,063 bytes |
| Serialized results | 8,968 bytes | 8,960 bytes |

The full object provider also processed a generated 12-second rotating clock in 4.512 s with automatic selection and 25.585 s with CPU forced. Both runs returned the same 60 timestamps, cut flags and labels. These timings exclude upload, transcription, database publication and other analysis jobs. Python tracing excludes native decoder, child process and GPU memory. The tests cannot establish accuracy around decision thresholds, sustained throughput, or memory growth over 6 or 120 hours.

## Frame decode overlap

Run `uv run python -m tools.prefetch_bench`. The workload is one generated 60-second FFmpeg testsrc2 recording at 320 × 180 and 12 fps. A deterministic stand-in hashes each encoder input, emits a fixed-width payload and waits 40 ms per batch. This isolates overlap with decoder and preparation work. The run uses Python allocation tracing and includes setup for the reader. It excludes real model startup, inference, SQL, storage, GPU and native decoder memory.

Four alternating trials per version on Windows, concurrent with the synthetic GPU browser suite, gave the following local measurements. The baseline used the vision module from `64d343d` with the same harness. The candidate prepares at most one extra batch.

| Measurement | Serial | One batch ahead |
| --- | ---: | ---: |
| Median seconds | 4.7385 | 3.8405 |
| Peak traced Python bytes | 7,458,030 | 8,333,553 |
| Encoded samples | 240 | 240 |
| Calls | 20 | 20 |
| Payload bytes | 737,280 | 737,280 |

Every run produced the same fingerprint over encoder inputs, presentation times and retained cuts. This comparison cannot establish a real-world indexing rate or accuracy. The additional Python allocation is the cost of preparing a second batch.

## Long-video staging

`uv run python -m tools.stage_bench` builds 24,000 synthetic unit vectors in timestamped batches and reads the sequence twice. It compares the previous list with the current temporary frame store. A local Windows run with allocation tracing returned matching fingerprints. The figures cover the staging operation only.

| Storage | Peak traced Python bytes | Temporary bytes | Elapsed seconds |
| --- | ---: | ---: | ---: |
| List | 75,054,750 | 0 | 0.4134 |
| Staged | 18,931,332 | 73,922,000 | 0.9495 |

This trades temporary disk I/O for lower memory growth. Frames spill above 16 MiB per job, navigation records above 4 MiB. Neither threshold limits total process memory. Actual usage includes media preparation, caption vectors, retained change times, model buffers and database writes. Provision temporary space for the complete input and outputs. A failed stage cannot publish a partial index. Closing the job closes its temporary streams.

## Opening a library with 1,000 recordings

These local Windows measurements compare `bd6f968` with the P35 candidate. The browser and API were timed separately. Both used synthetic catalogs. Their times cannot be added to estimate page load time.

| Production browser build | Baseline | Candidate |
| --- | ---: | ---: |
| Initial JavaScript, kB (gzip) | 390.00 (125.14) | 317.93 (102.39) |
| Initial CSS, kB (gzip) | 38.33 (9.31) | 22.41 (6.10) |
| Recording entries in the initial view | 1,000 | 36 |
| Median from catalog response to rendered list, ms | 934 | 72.5 |
| Median to filter down to the last recording, ms | 123.5 | 11 |
| Used JS heap after rendering, MB (sample) | 22.31 | 3.77 |

Six fresh headless Chromium contexts at 1340 × 850 loaded the production build with intercepted API responses. Timing ended one animation frame after the expected entries appeared. The filter used the same title in both builds. Preview IDs were null and the baseline attempted six unsuccessful playback lookups. The heap samples are snapshots. Peak browser memory, decoding, and real network delays remain unmeasured. The UI still receives the full permitted catalog for filtering and counts.

| Local API | Baseline | Candidate |
| --- | ---: | ---: |
| First catalog and six preview IDs after login, ms | 1,041 | 411 |
| Warm catalog alone, median ms | 323 | 170 |
| Warm catalog and six preview IDs, median ms (max) | 940 (1,046) | 170 (222) |
| Complete sequential lookups per second | 1.05 | 5.68 |
| SQLAlchemy statements per warm lookup | 90 | 14 |
| New database connections per warm lookup | 7 | 0 |
| Uncompressed catalog response, bytes | 169,982 | 227,982 |
| Peak traced Python allocations for one lookup, bytes | 1,747,325 | 1,703,137 |

FastAPI TestClient used a local reviewer and the same PostgreSQL fixture in Docker. Each published video had one revision, an MP4 rendition and full search and playback grants. There were no observations or jobs. The ordered catalog fields and first six preview IDs matched across all runs. The baseline fetched those IDs sequentially from the playback endpoint. The candidate includes authorized IDs with the catalog, adding 58 bytes per row in this fixture. No additional data is persisted.

Each build ran one initial request sequence, ten warm sequences and one separate allocation trace. Database statistics were settled before comparison. An earlier first read after bulk insertion took about 14 seconds with fresh tables. Check PostgreSQL statistics when investigating slow imports. The sample excludes parallel fetches, media bytes, native and database memory, and model inference. It provides no estimate of production concurrency, sustained indexing, accuracy or language coverage. Use the P24, P25 and P35 regression checks for ordering, permissions, replay and connection lifetimes. Timing thresholds are hardware dependent.

### Catalog fields by screen

On 24 December 2026 the [P24 catalog test](../tests/test_p24_library.py) compared three reads of the same rolled-back PostgreSQL fixture. The viewer could search 999 of 1,000 recordings. Four of those 999 had no permitted video poster. The test compares ordered rows, every returned field, the snapshot and the policy epoch against the full response.

| GET /videos | Screens | Compact JSON bytes | SQL statements |
| --- | --- | ---: | ---: |
| Default | Dashboard and ingest | 225,730 | 10 |
| `?view=summary` | Search and recording tools | 172,783 | 10 |
| `?view=names` | Settings coverage selector | 66,026 | 4 |

Run `uv run pytest -qs tests/test_p24_library.py -k catalog` on a migrated fixture. The counts start at the catalog snapshot and exclude session lookup and HTTP overhead. Sizes use compact JSON with UUIDs rendered as strings, before compression. This fixture has no evidence rows or recovery jobs. The comparison measures data volume, with no latency or concurrent load claim. All three views still return every authorized recording.

## Search, job history and connection use

The next local Windows comparison starts at `63c02b2`. It uses generated data in isolated PostgreSQL databases and a production web build in Chromium. Each row isolates one operation. The Jobs comparison uses the same candidate query with and without the 021 index.

| Operation | Before | After |
| --- | ---: | ---: |
| Two subtitle steps, 1,000 reviewed recordings without cues | 8,010 statements, 23.779 s | 18 statements, 0.171 s |
| Object label with no match, 130 sources | 138 statements | 2 statements |
| List 20 older jobs among 20,022 events, median | 318.23 ms | 5.16 ms |
| Search shelf, 1,000 recordings, mounted canvases | 1,000 | 11 |
| Search screen, total DOM elements | 16,252 | 1,418 |
| Search catalog response to first shelf entry, median | 412.5 ms | 107.5 ms |
| Initial JavaScript, kB (gzip) | 317.93 (102.39) | 318.68 (102.62) |
| Physical connections opened by nine empty claims in three lanes | 9 | At most 3 |

Sequence timing is a single sample per version. The statement counts measure SQLAlchemy executions inside the search operations. They exclude HTTP and model work. Sequence now authorizes batches of up to 128 revisions for search and playback. The track test also found a known label. Dense transcripts, large positive result sets and correction-heavy libraries need separate measurements.

The job query ran against a temporary copy of the prior table structure with 20 stage events, two measurements and 20,000 unrelated events. Each median uses five calls after a first call. All 20 stages and both measurements matched. Generic and custom PostgreSQL plans could use the indexed JSON property. Index build time, extra disk usage and write cost remain unmeasured.

Four fresh Chromium contexts per build at 1340 × 850 used intercepted responses. Timing ended one animation frame after the first shelf link appeared. The shelf renders a moving window, while the recording picker and catalog response still include every permitted recording. The sample excludes media decoding and network transit.

The worker test checks connection reuse and disposal on cancellation. The API test takes a conflicting library lock from another transaction at the first response body for both the catalog and Jobs list. Both endpoints had returned their connections by then. These checks cover resource lifetime. Production throughput, fairness, revocation under load and tail latency remain open.

Run `uv run python -m tools.verify` separately for P21, P22, P24, P25 and P35 on a migrated fixture. The checks enforce result semantics, query and DOM bounds, index eligibility and connection lifetimes. The elapsed times above are observations on one development machine.

## Indexing and search with unchanged evidence

On 24 December 2026, the P35 comparison used `9b46316` and the candidate on Windows, PostgreSQL 17 in Docker at migration 021, and an RTX 4060 Laptop GPU. It used generated data, the same installed model revisions, and one request at a time. No migration, reindex, model change or additional persistent storage is required.

| Operation | Before | After | Peak traced Python bytes before → after |
| --- | ---: | ---: | ---: |
| Index a generated 14-second recording, mean of two runs | 12.795 s | 11.214 s | 4,974,714 → 5,063,248 |
| Twelve batch checks, warm median of five runs | 618.67 ms | 161.47 ms | 179,508 → 109,254 |
| Quoted match on edited captions | 190.81 ms | 28.14 ms | 385,529 → 282,262 |
| Term match on edited captions | 176.60 ms | 84.19 ms | 394,108 → 287,111 |
| Term query without a hit | 190.06 ms | 60.55 ms | 127,545 → 122,925 |
| Frequent two-term match | 13,809.87 ms | 178.25 ms | 392,048 → 291,918 |
| Read 12,000 current cues without scoring | 551.59 ms | 378.71 ms | 6,126,149 → 6,068,873 |

**Worker.** The generated lantern clip had 120 supplied cues, one every 100 ms for the first 12 seconds. Each run started a cold encoder process. The run order was baseline, candidate, candidate, baseline. Dispatch through publication took 12.204, 10.657, 11.771 and 13.385 seconds. Physical connections from claim through publication fell from 27 to 4. The separate batch probe ran the actual lease and review checks inside the indexing stage without inference. It opened 12 new connections before and zero after pool warmup. A fresh transaction still checks every batch. The worker releases its connection during inference.

All four runs produced identical caption and frame vectors (534,528 bytes), 14 sample times, 125 segment spans and the same ordering, scores and evidence for four literal, combined and visual searches. Each first hit was at 4,000 ms. The comparison used the core search service before optional multimodal refinement. It excluded upload and queue time.

**Transcript.** Use the rolled-back catalog fixture and `add_cues` in [the regression checks](../tests/test_p35_pipeline.py) with 12,000 rows, two successive edits on every hundredth cue and current PostgreSQL statistics. The table reports seven warm calls to `transcript_matches` with a limit of 20 and five warm calls to `score_cues` without a query vector. Measure Python allocations in a separate call. The no-hit execution plan went from 24,000 correction index probes to one scan of 240 edits. The frequent-match baseline was particularly sensitive to the SQL plan. Timings exclude HTTP, inference and reranking.

A separate comparison on the same 513 rows matched all 64 responses after excluding the random run ID. It covered 16 queries across four combinations of language and recording scope, including exact punctuation, edits, non-Latin text, a question and a visual constraint. All 513 dense scores and projected cue rows also matched exactly.

**GPU.** Three cold text-to-frame runs per build each followed the first request with eight warm queries. The median increase in device memory after the first request fell from 995 to 725 MiB. All query vectors matched byte for byte. Cold median latency was 7.94 s before and 6.42 s after, with substantial startup variation. The image tower still loads on the first actual image batch.

Python tracing excludes PostgreSQL, native and child process allocations. The GPU readings include other desktop activity. A single generated recording cannot provide a source-level confidence interval or establish accuracy on real media. Large edit histories, concurrent traffic, sustained 6-hour and 120-hour indexing, and independently labeled relevance and timing remain open.


## Offline replay and loss intervals

Run `uv run python -m tools.replay_report` with FFmpeg available. The tool generates
a six-second, 4 fps test clip in temporary storage. It paces the same compressed packets
at 1×, 2× and 4×. Capture lag is the maximum wall-clock delay relative to scheduled
delivery, measured before deliberate reordering. The peak counts compressed ring
payloads only. The reference file and comparison buffers are outside that budget.

One packet arrives one frame late and another arrives 2.5 seconds late. The byte
budget forces eviction of the first six frames. Expected losses in milliseconds are
[0, 1500) from byte pressure and [2000, 2250) from excessive lateness. Review stops
at 3000 ms. The uninterrupted reviewed prefix ends at 0 until the first gap is
recovered, then at 2000 until the late packet is recovered. Replay checks packet
identity, event time and bytes against the fixture. The ring keeps its 30-second
age bound. An expired packet needs an independent retained copy for repair.

These diagnostics do not authorize publication. Persisted checkpoints, capture clock
drift, unknown entrants, multi-feed load, real reconnects and idle withdrawal still
need live validation.
