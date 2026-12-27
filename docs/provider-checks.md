# Local provider and ingestion checks

This checklist maps the pinned [branch audit](branch-comparison.md) to repeatable evidence for [issue #32](https://github.com/gnanaprakash2918/AI-Media-Indexer/issues/32). Run it in a local fixture environment. Keep the media store and database isolated from production.

`uv run python -m tools.provider_checks` walks a 120-hour timeline, including the final short clip, and checks continuous ownership and restart at every ten-minute boundary. It reads no recordings. This measures window arithmetic only.

For installed processors, generate the sample with `uv run python -m tools.make_fixture --out .local/fixtures` in a fresh fixture workspace. Run `uv run python -m tools.provider_checks --installed` with local retrieval enabled. This explicitly requests local inference on synthetic inputs. The tool invokes each check separately and fails if a required check fails, times out or is unavailable. The Windows checks use the configured encoder, speech, tracking and clip environments. They use no personal recordings. Compare the returned measurements before making a quality claim.

| Earlier work | Reproduction and boundary |
| --- | --- |
| CLI and transcription packs M and S | P06 tests multi-part resume, input integrity and sidecars. P11 checks word ownership and delayed speech across windows. The speech smoke test compares synthetic English speech to the normalized reference. It provides no Tamil accuracy evidence. |
| Orchestration pack O | P10 tests model registration, voting and explicit installation. The event benchmark measures a clock, a tone and their overlap. A local vote does not switch on a provider. |
| Query pack Q | P12 checks sampled frames, overlapping clip windows and versioned projections. The encoder check exercises BGE-M3 and SigLIP 2. The comparison benchmark feeds four generated colors and misleading captions to the installed reranker. This is a narrow grounding check. |
| Ingestion pack I | P06, P07 and P08 check upload replay, batch ownership, time offsets and sparse reads at hour 100. Select folders explicitly in the browser. No host filesystem crawler is enabled. |
| Architecture packs A and X and the hybrid scheduler | P04 tests lease expiry, writer fencing, heartbeats and exclusive GPU stages. P35 checks resource ceilings, cancellation, backpressure and batch checks. The staging benchmark compares two replays of 24,000 synthetic frames against an in-memory reference. |
| Earlier enrichment and distribution options | Emotion, depth, lyrics, external enrichment and distributed execution have no verified adapters in this profile. Report them as unavailable. No remote service or model download is enabled by these checks. |

Run `uv run python -m tools.verify Pnn` for each phase listed above, replacing Pnn with its phase ID. [P38](receipts/P38.md) still requires an independently authorized real 120-hour recording, an interrupted run and matching per-core receipts. Only the existing live qualification process can establish that claim.
