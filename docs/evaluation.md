# Evaluation

Use recording groups for splits, keeping edits, extracts and dubs together. Freeze reviewed labels in a private test environment. Supply the truth and prediction JSONL fields specified in BUILD.md. Run `uv run python -m eval.score --truth eval/locked.jsonl --predictions .local/candidate.jsonl` and `uv run python -m eval.compare --truth eval/locked.jsonl --baseline .local/baseline.jsonl --candidate .local/candidate.jsonl`. The paired comparison weights each original recording equally and resamples groups with replacement.

The local test covers duplicate hits, missing IDs, wrong-video ranking and abstentions. A second reviewer, 500 held-out questions, per-language reports, verified claims and latency measurements remain required for qualification. No language or model quality is certified.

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
