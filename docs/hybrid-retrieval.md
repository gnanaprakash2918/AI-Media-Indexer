# How the hybrid search works

**The main goal is to find the right occurrences within a fixed amount of review time.** A top-ranked still can be correct while the next few stills repeat the same appearance. Conversely, a frame may resemble a description without supporting the requested action. Measure retrieval, evidence verification, time ranges and latency separately.

## From a recording to a citation

1. [Indexing](../src/indexer/worker/stages/index.py) prepares a reviewed rendition on the presentation clock and reads supplied subtitles or available speech recognition. The [frame sampler](../src/indexer/worker/stages/vision.py) keeps periodic images, cuts and significant movement. Compatible visual and text embeddings stay in separate model spaces. Overlapping video-window embeddings are optional.
2. [Segmentation](../src/indexer/media/boundaries.py) combines measured cuts, changes in embedding distance and transcript pauses into events. Chapters contain consecutive events. Keyframes mark distinctive samples within events. Indexed records and their publications are scoped by library and revision. Face, voice, sound, object and screen-text observations have separate coverage. A missing detector says nothing about absence.
3. [Search routing](../src/indexer/api/routes/search.py) preserves explicit phrases, channels, languages, named tracks and temporal constraints. Searchable, playable revisions pass through [authorization](../src/indexer/search/sources.py) in pages. [Multimodal retrieval](../src/indexer/api/routes/similar.py) scores compatible frames and current cue versions. [Fusion](../src/indexer/search/moments.py) binds observations to shared times, merges rankings and preserves individual source evidence. A caption and its semantic match share one vote. The optional rerankers can compare text and close visual contenders.
4. Accurate visual search starts from that ranking. An [edited timeline](../src/indexer/search/timeline.py) links the authorized frame scores to events using binary search on half-open intervals. The review page and search apply the same split, merge and reset rules. No new transcript copy, index migration or generated scene caption is needed.
5. The [review planner](../src/indexer/search/hybrid.py) keeps the first positive Fast frame. It combines three rankings for the remaining slots using reciprocal rank fusion. These rank events by the existing multimodal order, their highest-scoring sampled tick, and the mean query similarity of their representative keyframes. Events skipped by the first pass retain their measured peak positions for that ranking. Only the measured tick can become evidence. A scene mean can influence selection but cannot confirm a claim.
6. The [agent](../src/indexer/api/routes/agent.py) tries different events before repeats, with a configurable image budget per pass. For motion it needs three ordered frames, including the anchor, inside the same known event. Extremely short events can still be suggestions. Accurate checks additional scenes after the first success and separates unconfirmed alternatives from verified clips. The agent can make one corrective pass if none succeeds. Authorization, revisions, cues, supporting fragments, indexed ticks and event bounds are checked again. Additional face, voice and sound context describes overlap. It cannot identify a person or verify an action.
7. [Clip search](../src/indexer/api/routes/clip_search.py) uses its own clip encoder. The middle of each real window identifies the event for slot allocation. The best window per event gets priority, with remaining slots filled by score. The independent still candidate remains eligible. The verifier receives the original ordered window and positive overlapping windows can merge. This endpoint has its own model cost and is separate from main Accurate search.

## What we borrowed

| Reference | Useful idea | Local implementation and limits |
| --- | --- | --- |
| [HAVEN](https://arxiv.org/html/2601.13719v1) | Hierarchical browsing, audiovisual entities and targeted inspection | Use existing chapters, corrected events, timed track references and evidence checks. Reviewed names stay explicit. There is no generated global narrative or autonomous identity assignment. |
| [VideoRAG](https://arxiv.org/html/2502.01549v1) | Coarse text and visual retrieval followed by detailed inspection of relevant clips | Link the measured transcript, screen, visual and track evidence in time. Only selected candidates go to visual review. Long-range semantic graph traversal and dense recaptioning are outside this implementation. |
| [VideoTree](https://arxiv.org/html/2405.19209v1) | Use query relevance to allocate inspection across representative frames | Pool indexed keyframe similarities while retaining short-lived peaks. Reuse existing cuts and avoid recursive clustering during each request. |
| [Retrieval-Augmented Generation over a Video Corpus](https://arxiv.org/abs/2501.05874) | Combine retrieved frames and text as downstream evidence | Existing comparison uses the sampled frame with bounded caption, OCR, object or sound context when available. A textual reference alone cannot confirm motion. |

The repository's earlier `new-revamp` revision `604e39a` used a tool loop in `apps/api/agent/haven.py`, a retrieval and synthesis path in `apps/api/agent/vrag.py`, and generated scene and entity summaries in `apps/worker/stages/s3_hierarchy.py`. The current implementation keeps the scope and evidence checks in the application and bounds the number of model calls. This is a hybrid of selected techniques. A head-to-head comparison with the research systems would require the same corpus, questions, tasks and compute budget.

## How Accurate checks brief actions

For an unnamed visual action the [review planner](../src/indexer/search/hybrid.py) examines up to nine ranked events for the default three review slots. This adapts the short-range inspection tool in [HAVEN, section 3.3](https://arxiv.org/html/2601.13719v1) and relevance-guided exploration in [VideoTree](https://arxiv.org/html/2405.19209v1). It reuses local SigLIP scores and the edited event boundaries. It requires no new index and stays within the existing number of model-reviewed clips.

1. The first Fast candidate keeps its place. In each shortlisted event, examine indexed samples within 1.2 seconds of the candidate. Stop at an event boundary or a similarity drop of at least 0.035 or 15% of the anchor score, whichever is larger. Only positive scores can support a sequence.
2. Choose three ordered observations including the original timestamp, with adjacent frames 100–600 ms apart. Prefer views on both sides, then wider spacing. An action near an edge can use a sequence on one side. When there is no such sequence the verifier retains its usual spacing.
3. After the first result, a sequence can move ahead of an isolated candidate within 0.035 similarity. These provisional thresholds affect review order. A stationary object can also receive high scores in three frames.
4. The server checks that all selected times still belong to the same authorized revision, compatible frame index and current event. Decoding must hit the exact indexed millisecond for all three views. The [motion prompt](../src/indexer/providers/prompts/motion_v2.py) asks for a description of the change before the model judges the match. An independent second call checks the description and request against the same images. A malformed response can be retried once using only the validation error codes and the original input. A second failure leaves the action unverified. The citation stays attached to the original sample.

5. For a single explicit English direction such as “left to right” or “upward”, the [direction check](../src/indexer/search/motion.py) can veto a proposed match before the confirmation call. It measures how the center of the changing pixels moves between consecutive image pairs. A pair with less than 0.1% appreciably changed pixels cannot support continuous movement. For localized change, a dominant shift over 2.5% of the image in the opposite direction also vetoes the match. Widespread changes, camera pans and ambiguous directions receive no directional inference. This check cannot track individual subjects. A pause, multiple moving objects or a moving background can mislead it.

This selection is used for motion in Accurate with hybrid retrieval. Fast, still-image searches, named tracks and the four-frame clip encoder keep their own paths. The implementation uses no global generated narrative and makes no speaker identification.

## Paired motion replay on 29 December 2026

The [local comparison](../eval/motion_inspection.py) generates ten four-second videos at 25 fps and runs the installed SigLIP 2 encoder and Qwen3-VL-2B verifier on a GeForce RTX 4060 Laptop GPU. It uses the same top-ranked timestamp, once with automatically detected scenes and again after merging events within the chapter. These are two views of the same recordings. Six videos show the red ball used during development. The other four use a blue square moving vertically with the same thresholds and prompts.

The first number in each pair below is the previous result. The second uses adaptive inspection. **Visible** requires the colored shape in all three decoded images, moving more than five pixels in the requested direction between consecutive images. **Accepted** requires both model decisions to support the action. Each set includes a stationary and a reverse-direction recording as negatives. The planner and model see no ground-truth labels or object coordinates.

| Query and timeline | Visible positives | Accepted positives | Accepted negatives |
| --- | ---: | ---: | ---: |
| Red ball moves right, automatic | 3 → 4 of 4 | 0 → 4 of 4 | 0 → 0 of 2 |
| Red ball moves right, merged | 1 → 4 of 4 | 0 → 4 of 4 | 0 → 0 of 2 |
| Blue square moves up, automatic | 2 → 2 of 2 | 0 → 2 of 2 | 0 → 0 of 2 |
| Blue square moves up, merged | 0 → 2 of 2 | 0 → 2 of 2 | 0 → 0 of 2 |

The comparison holds the leading candidate fixed and evaluates the images and the model separately. It excludes query classification, optional reranking and the remaining candidates. The previous path used fixed spacing and the original motion prompt. The new path uses query-adaptive inspection, a description-first prompt, one schema retry on malformed replies and the directional veto. The score change combines those interventions.

These are development controls. The first run using the revised prompt falsely accepted the downward-moving square in both scene layouts and the stationary square in the merged layout. That failure motivated the veto. Both sets have therefore informed the implementation. The sample is too small to estimate accuracy for natural footage or other languages. See [evaluation](evaluation.md) for replay commands.

## Paired experiment on 24 December 2026

The [27 December follow-up](occurrence-recall.md) adds Fast search to the replay, uses one-to-one matching for overlapping intervals and measures the effect of near-tie ordering. The table below records the earlier experiment.

Run `uv run python -m eval.hybrid` from a local fixture installation with FFmpeg, the installed SigLIP 2 encoder and `LOCAL_RETRIEVAL=true`. The [experiment](../eval/hybrid.py) creates temporary H.264 recordings from the four [shape controls](../tools/clip_bench.py). It decodes, samples, embeds and segments them using the indexing code. Both selectors use identical query and frame vectors. No catalog, private media or external model service is involved.

Each of four prompts runs on each of five recordings. Count a distinct occurrence once if any of the first three proposed ticks falls inside its exact generated interval. A long preview receives no extra credit. The prior path uses the same first-pass fusion and spaced frame suggestions with event selection disabled. Both paths bypass optional reranking and generation. Each timing is the median of ten warm selection replays per prompt, pooled across four prompts per recording. These times exclude decoding, encoding, timeline construction, database reads and model verification.

| Recording | Length | Samples | Prior found | Hybrid found | Prior selection | Hybrid selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single appearances | 20 s | 20 | 4/4 | 4/4 | 0.188 ms | 0.481 ms |
| Rapid cuts | 7.2 s | 17 | 7/12 | 12/12 | 0.126 ms | 0.298 ms |
| Long shots | 144 s | 144 | 7/12 | 12/12 | 1.150 ms | 1.389 ms |
| Mixed lengths | 70.4 s | 78 | 7/12 | 12/12 | 0.541 ms | 0.827 ms |
| Shuffled order and lengths | 106 s | 118 | 10/16 | 12/16 | 0.873 ms | 1.340 ms |

The first tick was identical and correct on all 20 prompt-recording pairs. Overall occurrence recall at three proposals rose from 35/56 (62.5%) to 52/56 (92.9%). The final recording has four appearances per prompt, so only 12 of 16 fit the review budget. Warm selection took an additional 0.17–0.47 ms per query on this machine. Loading the timeline and rechecking it incur additional database work.

**Trade-off.** A separate rolled-back database check used the 14-second synthetic lantern fixture and the installed encoder. Both settings selected the blue section at exactly 4,000 ms first. With event selection, the black section at 0 ms moved ahead of repeated blue frames. The planner can therefore spend a slot on a distractor when there is only one true occurrence. Both runs decoded three ordered images per inspected anchor and passed final source checks. This check used no model-generated verdict.

These are **development controls**. An initial run missed one mixed-length shot. The first pass had suppressed it and the initial implementation put all unobserved events last. A separate regression test reproduces that failure. The table reports the rerun after correcting the ranking, plus the shuffled case added afterward. All clips reuse the same four simple subjects. The experiment tests coverage of proposed ticks. Real motion, occlusion, speech, person matching, multilingual intent, abstention, start and end errors, and end-to-end latency still require independent evaluation.

## Configuration and next checks

- `HYBRID_RETRIEVAL=true` enables event selection for Accurate visual review and clip search. Fast visual search also uses these stored event boundaries. Set it to `false` and restart the API to disable timeline use in Fast search. Query-score valleys and near-tie ordering still apply. Existing indexes remain usable. Explicit transcript searches need no visual timeline.
- `VISUAL_REVIEW_BUDGET=3` is the per-pass image budget. Set it from one to nine within the existing agent shortlist. A larger value raises the potential number of verification calls. Timeouts and unavailable evidence can reduce actual inspections. No query-specific terms, video identifiers or prompt-specific weights are required by this planner.
- For a real decision, freeze recording-disjoint labels and run the [paired evaluation](evaluation.md) using the same hardware and model versions. Report first correct rank, distinct recall, wrong-video rate, boundary errors, false supported answers and cold and warm latency by query type. Include repeated actions, visually similar distractors, off-screen speech, overlapping speakers, scene edits and negative questions. Compare Fast, Accurate with event selection disabled and Accurate with it enabled. No claim of optimality follows from these controls.
