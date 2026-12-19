# Evaluation

Use recording groups for splits, keeping edits, extracts and dubs together. Freeze reviewed labels in a private test environment. Supply the truth and prediction JSONL fields specified in BUILD.md. Run `uv run python -m eval.score --truth eval/locked.jsonl --predictions .local/candidate.jsonl` and `uv run python -m eval.compare --truth eval/locked.jsonl --baseline .local/baseline.jsonl --candidate .local/candidate.jsonl`. The paired comparison weights each original recording equally and resamples groups with replacement.

The local test covers duplicate hits, missing IDs, wrong-video ranking and abstentions. A second reviewer, 500 held-out questions, per-language reports, verified claims and latency measurements remain required for qualification. No language or model quality is certified.
