# Why a correct first result can hide missed timestamps

The same subject can leave and return several times during one subtitle. A frame can also be correct even when its padded playback window overlaps a stronger result. Evaluate the **measured frame time** against each labelled appearance and separately check whether the player still offers the corresponding seek link.

## What changed

| Stage | Where evidence disappeared | Change |
| --- | --- | --- |
| Sampling | A small, brief change could disappear before the next periodic sample or fall inside the motion cooldown. | Detect localized clusters of change, preserve periodic coverage and cuts, and keep the five-sample-per-second budget. Four generated 80 ms patch controls went from zero captured to four. Short events can still fall between samples. |
| Text | Only the first 350 characters reached the dense encoder. Repeated missing texts also consumed the fallback allowance. | Embed overlapping windows across the whole cue, pool into one normalized vector, and reuse identical inputs. Charge the fallback budget for distinct inputs per revision. BGE-M3 selected the right cue in 4/4 generated long-prefix cases, up from 1/4. Pooling can still dilute a short detail. |
| Search | Spacing rules suppressed independent returns within four seconds, or three seconds for named tracks. A long caption could absorb many visual hits. | Apply spacing inside an event. Use the current timeline and split on a substantial drop and recovery in the query scores. Preserve the caption's own vote and let other visual peaks compete separately. Keep quoted overlap and person constraints. |
| Ranking | Several nearly identical frames from a long shot could occupy every slot. | Let a different event precede a near-tied repeat. Keep the best frame, every original similarity and the remaining results available for pagination. |
| Results | Overlapping previews and five-second grouping folded distinct matches into one link. | Carry the visual group through fusion, pagination and the player. A database regression now traverses 36 distinct observations in less than four seconds across pages. This uses injected vectors to stress pagination beyond real sampling density. |

Event boundaries guide selection. They do not establish an action's start or end. A score valley must recover by at least 0.035 and 15% of the weaker peak. These are local heuristics. A continuous plateau without a stored boundary or score valley can still conceal a return.

## Research behind the design

| Research | How it informs these changes |
| --- | --- |
| [QVHighlights](https://arxiv.org/abs/2107.09609) and [When One Moment Isn't Enough](https://papers.nips.cc/paper_files/paper/2025/hash/faaa187af979e46dc54f4d43f8b815b2-Abstract-Conference.html) | Measure multiple disjoint answers per query and keep top-hit accuracy separate from coverage. |
| [EaTR](https://arxiv.org/abs/2308.06947) and [boundary-sensitive pre-training](https://openaccess.thecvf.com/content/ICCV2021/papers/Xu_Boundary-Sensitive_Pre-Training_for_Temporal_Localization_in_Videos_ICCV_2021_paper.pdf) | Use observed temporal structure to distinguish adjacent events. Class similarity alone is a poor boundary detector. |
| [Zero-shot retrieval from frozen vision-language models](https://openaccess.thecvf.com/content/WACV2024/papers/Luo_Zero-Shot_Video_Moment_Retrieval_From_Frozen_Vision-Language_Models_WACV_2024_paper.pdf), [CG-DETR](https://arxiv.org/abs/2311.08835) and [REZE](https://arxiv.org/abs/2608.04480) | Look at the query-conditioned score sequence as well as scene cuts. Here a decline followed by recovery can separate peaks without another model call. |
| [UniVTG](https://openaccess.thecvf.com/content/ICCV2023/papers/Lin_UniVTG_Towards_Unified_Video-Language_Temporal_Grounding_ICCV_2023_paper.pdf) and [training-free temporal grounding](https://arxiv.org/abs/2408.16219) | Distinguish salient samples, sustained foreground and evidence of motion. A static frame alone cannot verify an action. |
| [TVR](https://arxiv.org/abs/2001.09099) and [multimodal guidance for long video](https://openaccess.thecvf.com/content/ICCV2023/papers/Barrios_Localizing_Moments_in_Long_Video_Via_Multimodal_Guidance_ICCV_2023_paper.pdf) | Keep visual and subtitle observations individually retrievable. Fuse them where the measured times support the query. |
| [BGE M3](https://arxiv.org/abs/2402.03216) and [Late Chunking](https://arxiv.org/abs/2409.04701) | Context and granularity matter. The existing dense encoder runs on bounded overlapping windows here. The pooling step does not implement token-level late chunking. |
| [Maximal marginal relevance](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf) and [Soft-NMS](https://arxiv.org/abs/1704.04503) | Balance relevance and novelty while preserving weaker alternatives. The latter paper deals with spatial detections. Here a small ranking adjustment applies to repeated visual events in time. |

The papers motivate the experiments. The thresholds, selection rules and data below belong to this project. No published model results transfer to this collection.

## Paired development checks on 27 December 2026

Run `uv run python -m eval.hybrid` with local retrieval enabled, FFmpeg, the installed SigLIP 2 encoder and the default three review slots. The program creates five temporary recordings and embeds each once. Each of four prompts has labelled half-open intervals. Each unique tick can match at most one interval, with earliest-ending eligible intervals assigned first. Preview padding gets no credit. The fixed-spacing comparison disables event divisions on the same samples. Fast measures first-pass fusion. Accurate measures the shortlist before visual verification. This comparison isolates selection and excludes optional reranking.

| Recording | Appearances | Fixed spacing | Divisions alone | Fast after reranking ties | Accurate proposals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 4 | 4 | 4 | 4 | 4 |
| Rapid | 12 | 7 | 12 | 12 | 12 |
| Long | 12 | 7 | 7 | 12 | 12 |
| Mixed | 12 | 7 | 7 | 12 | 12 |
| Shuffled | 16 | 10 | 10 | 12 | 12 |
| Total | 56 | 35 | 40 | 52 | 52 |

The final run returned the same correct first tick for all three selectors on 20/20 searches. The divisions-only column comes from the Fast run at `c0bc1d0`. The shuffled recording has four appearances per prompt and three slots, so only 52 appearances can fit overall. One additional run found 36/56 with fixed spacing and 52/56 with Fast. Near-tied model outputs can change the fixed-spacing order across runs.

On one long shot three frames scored about 0.1927 while two later appearances scored about 0.192. The frame ordering now defers a repeated event by the smaller of 0.004 similarity units or 2% of its score. The first occurrence of each event keeps its score for ordering. This margin was tuned on these controls. A similarly scored distractor may displace a useful repeat. The browser respects this ordering while showing the original similarities. Text, exact filters and verification scores receive no such discount.

When all events in a recording have a representative, the frame selector can stop looking for new events and fill the page from the remaining ranked stream. A regression uses a generator that fails if selection reads even one extra sample on a two-event plateau. For the five controls, median Fast selection took 0.159–0.758 ms per query, versus 0.084–0.664 ms for fixed spacing. The medians pool ten warm replays per prompt per recording. They exclude model inference, decoding, database access and timeline construction.

A separate test uses the actual search handler and a rolled-back fixture database. Run `uv run python -m pytest -q -s tests/search_models.py` with local retrieval and the installed models in an isolated fixture setup. The rapid clip lasts 2.4 seconds and contains 12 appearances. Against code at `67514a7`, Fast frame search found 4/12 within three results per query. At `3caf4b8` and after reranking ties it found 12/12. Each version found the right first result 4/4 times. Median warm handler times were 54.94, 36.49 and 34.22 ms respectively, excluding the first call per query. Eight measurements per version on a small local fixture cannot predict library latency or throughput. The caption and speech-versus-picture controls also passed.

## Follow-up checks for missing samples and results

The three-slot experiment measures a shortlist. It cannot tell whether later results are reachable. The `fast.distinct_by_depth` fields in `uv run python -m eval.hybrid` now measure four and ten results on those same scored frames. The default Accurate review budget stays at three. First-pass Fast rankings on the generated controls yielded the following counts.

| Results inspected per query | Four recordings with at most three appearances | Shuffled recording with four appearances | Total |
| --- | ---: | ---: | ---: |
| 3 | 40/40 | 12/16 | 52/56 |
| 4 | 40/40 | 16/16 | 56/56 |
| 10 | 40/40 | 16/16 | 56/56 |

Each of the four missing appearances ranked fourth. Increasing the number inspected changes the metric. It does not improve accuracy at three. These scores measure recall only. A returned list can contain unrelated frames, particularly when a subject appears fewer times than the number of results requested.

Additional controls cover independent failure modes.

- The sampler now retains two separate brief flashes 80 ms apart, a 10 by 10 pixel white patch on a 320 by 180 black frame, and a new scene late in a second of repeated cuts. For the last case it replaces a repeated image. The budget can still lose distinct events on busier material.
- The installed image and subtitle encoders both failed on token-dense inputs within the character limit. Both now complete using overlapping tokenizer windows. The regression checks normalization and separation of inputs. It cannot establish translation quality.
- Quoted searches now evaluate all eligible phrases before slicing the combined ranking. A two-caption test produced the same strongest corroborated result for page sizes one and ten. Long search descriptions are encoded in batches of at most eight clauses. An optional reranker with a shorter query limit is skipped for oversized requests.
- A database control has 36 observed times in one scene, of which two have nonpositive scores. Default grouping shows one representative. Individual inspection returns all 36 across pages, with the last two marked as weak. The test uses an artificial sampling density to stress the continuation logic.

## How to see every indexed frame

In **Video frames**, run a search, enable **Show individual frames**, then choose **Load all frames** if another page is available. In **All media** with **Fast** selected, use the same checkbox and **Load all matches**. Expand weaker suggestions when shown. Switching the checkbox reruns the submitted search in its original scope. The displayed count tracks loaded observations, including those already linked from another result.

Individual inspection includes weak similarities for manual review. It does not add votes to the normal ranking or bypass quoted overlap, person or review constraints. These controls apply to searchable frames in the current encoder space. Loading every sample from long recordings can be expensive. Select one recording to narrow the work.

## Applying and validating

Reload the API, worker and web app for the new search, indexing and display code. Retrieval can use existing compatible vectors and stored timelines. Keep `HYBRID_RETRIEVAL=true` to use stored scene boundaries in Fast search. Score valleys still work without the timeline. Choose **Reindex video** on affected recordings to refresh frames and transcript embeddings while preserving corrections. Reindexing costs additional work, especially for long cues. No schema migration or deletion of existing indexes is required for these changes.

These controls reuse four simple subjects. They measure proposed ticks, not accurate start and end boundaries, false positives on realistic distractors, verification success or real-world recall. Use [recording-disjoint evaluation](evaluation.md) with independently labelled ranges, negatives, fast actions, multiple languages, overlapping speakers and occlusion before making deployment claims. Report interval overlap, boundary errors, precision, distinct recall and cold and warm latency separately.
