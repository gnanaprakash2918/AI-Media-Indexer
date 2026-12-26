# What the search evidence supports

**A match is useful for finding a clip. An answer needs a source that supplies the requested fact.** This distinction comes from [Google Research on sufficient context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems-2/). Google Cloud also describes [checking claims against supplied facts](https://docs.cloud.google.com/generative-ai-app-builder/docs/check-grounding). The [10 million documents example](https://medium.com/%40ion.stefanache0/analyse-the-rag-pipeline-for-the-our-documents-docs-ingestion-f0be4610cb8d) is reported as a design interview question. I found no primary Google result establishing its hallucination rate.

## How a question travels through search

For a question like “When does the ferry depart?” the transcript may say “The ferry leaves at noon.” A literal all-terms lookup misses this cue. A semantic match alone might lead to “The ferry ticket office opens at eight.”

1. **Keep the scope.** The query planner preserves quoted phrases, explicit channels, reviewed people, simultaneous evidence and supported time constraints. It rejects ambiguous constraints it cannot express. All-media time and location questions can use speech even when a verb suggests an action. The repository's [hybrid retrieval guide](hybrid-retrieval.md) describes how clips, events and sampled frames stay tied to their original times.
2. **Retrieve complementary evidence.** Fast all-media search and the question path in Accurate and Ask AI now include [BM25](../src/indexer/search/sparse.py) for eligible open questions. The lexical score uses frequency saturation, inverse document frequency and length normalization as described in the [BM25 review](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf). It complements [dense passage retrieval](https://arxiv.org/abs/2004.04906) via the existing [BGE-M3](https://arxiv.org/abs/2402.03216) text space. SigLIP, OCR, event and track inputs stay separate. The strict transcript endpoint, quoted, paired and ordinary keyword lookups retain their existing semantics.
3. **Limit what can influence a ranking.** Only current, published, edited captions from the approved search and playback scope enter the corpus. Recording and language filters apply before scoring. The BM25 parameters are k1 = 1.2 and b = 0.75. Bounded review and the scale benchmark keep up to 100 candidates per query term and another 100 for multi-term matches. A provisional length of 16 tokens is used only to prune. This approximation can drop a relevant cue. Pageable All media keeps all matching references for final scoring, so the bounded benchmark understates its memory cost. Final scores use the measured corpus mean and document frequencies. When no caption vectors are being scored, PostgreSQL counts words in obvious ASCII nonmatches without sending those cues to Python. Unicode text still goes through the same Python tokenizer. Tests compare the statistics and scores from both paths.
4. **Fuse and rerank.** [Hybrid retrieval](https://docs.cloud.google.com/spanner/docs/hybrid-full-text-vector-search) and [RAG-Fusion](https://arxiv.org/abs/2402.03367) motivate combining rankings when raw scores have different scales. Exact terms, dense captions and BM25 on the same cue share one weighted reciprocal-rank vote. BM25 alone is a suggestion. The existing optional English cross-encoder and visual comparisons operate on bounded candidates. Distinct caption text gets priority over repetitions from the same recording, retaining the original cue IDs and times. This reduces redundant context, a practical response to [long-context position effects](https://arxiv.org/abs/2307.03172).
5. **Test sufficiency before answering.** The [source checks](../src/indexer/search/evidence.py) handle nearby identifiers, technical names, common instruction patterns, and selected English uncertainty and tense cues. Calendar and numeric disagreements in otherwise matching claims cause abstention. Repetitions cannot outvote a conflict. The reader keeps its clips and a visible warning. English sentence-case questions have an additional check for capitalized subjects. These are limited heuristics. Translations, aliases, ordinary capitalized words or different punctuation can cause false refusals. Subtle contradictions and malicious instructions may still pass. A quoted lookup may display the original untrusted text.
6. **Bind the answer to the source.** The [selector](../src/indexer/search/agent.py) can point to a single surviving text cue. Where several sources compete, a quote is required. The server accepts a wrong in-packet reference only when the answer uniquely copies a complete other cue. It never repairs a partial quote or invents a missing ID. The verifier checks the entire cue to be displayed against the original question. The application rechecks the selected source and authorization after inference. Generated image descriptions follow the existing separate visual checks. The selector and verifier use separate calls to the same local model and can share errors.
7. **Correct cautiously.** [Query rewriting](https://arxiv.org/abs/2305.14283), [Corrective RAG](https://arxiv.org/abs/2401.15884) and [Self-RAG](https://arxiv.org/abs/2310.11511) informed the review of the existing single retry. A rewrite can retrieve another candidate. It cannot change the user's question for verification, override a detected conflict or become evidence. No outbound web search or third-party inference was added.

## Techniques considered for a larger deployment

| Approach | Decision for this application |
| --- | --- |
| [Contextual retrieval](https://www.anthropic.com/research/contextual-retrieval) and [late chunking](https://arxiv.org/abs/2409.04701) | The timeline already provides surrounding events for visual selection. Contextual caption embeddings would need a versioned index and invalidation of neighbors after edits. Keep generated summaries out of citations. |
| [ColBERT](https://arxiv.org/abs/2004.12832) and [ScaNN](https://research.google/blog/announcing-scann-efficient-vector-similarity-search/) | Multiple token vectors and approximate nearest-neighbor retrieval need a storage budget, an authorization-aware index and measured recall against exhaustive retrieval. The streaming experiment below does not qualify an index at this scale. |
| [HyDE](https://arxiv.org/abs/2212.10496) and extra generated query variants | A guessed answer can introduce another time, name or price. Keep one bounded correction and compare further variants under matched latency and false-answer budgets. |
| [GraphRAG](https://arxiv.org/abs/2404.16130) and [RAPTOR](https://arxiv.org/abs/2401.18059) | Corpus-wide summaries can help broad synthesis. The current answer contract cites a particular moment. Hierarchical summaries need access boundaries, refresh rules and claim-level evidence for multiple recordings. |
| [ALCE](https://aclanthology.org/2023.emnlp-main.398/), [NoMIRACL](https://aclanthology.org/2024.findings-emnlp.730/), [conflicting evidence](https://arxiv.org/abs/2504.13079) and [RAGChecker](https://arxiv.org/abs/2408.08067) | Score citation correctness, missed answers, false answers and retrieval separately. These developer-written controls use explicit expectations and do not reproduce those benchmarks. |

## Checking answers and refusals

I compared revision `6bf9379` with `d0b5c3f` on this workstation using the installed Qwen3-VL-2B model, with greedy generation. There were 60 unique synthetic packets. A text answer needs the gold reference and the complete original cue. The two generated image controls check the correct frame and requested color or abstention. A response on an insufficient packet is a false answer. Invalid output receives no credit, even for an unanswerable question. This measures selection and verification with provided candidates, separately from retrieval and live user policy.

| Packet set | Correct before | Correct after | Correct answers before → after | False answers before → after |
| --- | ---: | ---: | ---: | ---: |
| Development | 22/28 | 28/28 | 12/13 → 13/13 | 5/15 → 0/15 |
| Follow-up, used for revisions | 11/16 | 15/16 | 5/8 → 7/8 | 2/8 → 0/8 |
| Fresh questions after freezing search | 12/16 | 16/16 | 7/8 → 8/8 | 3/8 → 0/8 |
| **Combined** | **45/60** | **59/60** | **24/29 → 28/29** | **10/31 → 0/31** |

Of the 35 answers given before, 24 were correct. Ten answered insufficient packets and one used the wrong citation. The revised system gave 28 answers, all correct, and declined one answerable case. Neither run had invalid model output.

| Set | Baseline mistakes by case ID | Remaining mistakes |
| --- | --- | --- |
| Development | number, clock, place, price, instruction, decoy | None |
| Follow-up | answer-date, answer-language, answer-id, absent-role, absent-contradiction | answer-date |
| Fresh | val-language, val-uncertain, val-count, val-conflict | None |

A wrong in-packet ID was paired with a partial registration date in the follow-up set. Correcting the ID from a short substring could misattribute evidence, so the system abstained. An earlier experiment allowed ID-only selection with several competing cues. It over-selected the first candidate and scored 25/28 on development. The final reader requires a quote in this situation.

The first two sets influenced changes. The last set was written after the search commit and run without further tuning. All three were authored in this session. The sample is small and includes repeated patterns. The figures cannot bound real-world hallucination rates. Agreement with a source also cannot establish that the original ASR, subtitle or video is true.

## Retrieval and cost

The [database tests](../tests/test_p22_rag.py) ask eight English questions in eight separate 25-cue catalogs. Each has 24 distractors and one answer. Fast all-media search placed the correct cue in the first three results **0/8 before and 8/8 after**. Dense retrieval and the optional neural reranker were disabled to isolate the new lexical path. This tests recovery in a fallback configuration. It does not estimate the change with every model enabled.

For timings, seed the rolled-back `search_catalog` fixture with `publish_captions` from [the relevance tests](../tests/test_p22_relevance.py). Use 11,999 numbered ticket-machine captions and one ferry departure cue. Set start times to the row number modulo 3,900 milliseconds and each duration to one millisecond. Refresh PostgreSQL statistics inside the test transaction for observations, publications, links, revisions, sources and corrections. Call `search.search` on one video with a page size of three and the same models disabled. Each median excludes one warm-up and includes seven requests. The baseline ran first. Other desktop jobs were running and these figures are descriptive.

| Fast request | Before | After | Returned evidence |
| --- | ---: | ---: | --- |
| Open ferry departure question | 77.09 ms | 243.56 ms | No candidate → one correct suggestion |
| Literal ferry quote | 65.45 ms | 62.43 ms | One exact result in both runs |

The initial BM25 implementation took 954.97 ms in a separate warm run. The SQL prefilter lowered the transfer and Python processing cost, leaving about 166 ms of additional work versus a baseline returning no candidate. One earlier optional literal timing run without refreshed planner statistics was stopped after a slow baseline lookup. Both reported builds used the same refreshed statistics procedure and an eight-second statement timeout. The literal difference is too small to support a speed claim. No HTTP, video decoding or model generation is included.

### Ten million generated captions

The [CPU probe](../eval/sparse_scale.py) streamed 10,000,000 generated cues for one question, including one million shuttle distractors and a single answer at the end. The answer ranked **first in 150.086 seconds**. The final term heaps occupied 102 of 400 possible slots, including shared references. This count excludes other memory. The probe includes generation and tokenization. It skips authorization, storage, network, model inference and other channels. Its inputs follow repetitive templates. One known answer cannot measure hallucination risk or establish interactive latency. The real application still reads approved revision pages, and dense scoring can retain additional candidates. A persistent, policy-filtered inverted index would be needed to avoid repeated full scans at this size.

## Reproduce locally

Run these from the repository root on the isolated fixture stack. The last command needs the existing approved local model and fixture profile. No test fetches a model or sends evidence to a service.

```powershell
uv run python -m tools.verify P22
uv run python -m tools.verify P34
uv run python -m eval.sparse_scale --cues 10000000
$env:LOCAL_RETRIEVAL = "true"
uv run python -m eval.rag_controls
```

The runner uses the original eight [grounding controls](../eval/grounding.py) unchanged, with additional [question packets and expected source IDs](../eval/rag_controls.py). Each set starts a fresh local model. The suite prints the case-set SHA-256, individual outcomes, counts and elapsed seconds. The three digest prefixes are `c66d5def4148`, `6f082303d4b2` and `b8522798880d`. To replay the older implementation, keep the evaluation files fixed and put the archived baseline's `src` ahead of the current `src` on `PYTHONPATH`. Check `indexer.__file__` before comparing results. The timings include cold startup on the first packet of each set.

Production acceptance still needs independently labeled, recording-disjoint data with real distractors, ASR and OCR errors, language slices, edits and withdrawals, ambiguous questions, multiple simultaneous users and long videos. Track retrieval recall, grounded precision, coverage, false answers on insufficient evidence, invalid outputs, and end-to-end median and tail latency separately. A system that refuses every question can achieve zero false answers and still be useless.
