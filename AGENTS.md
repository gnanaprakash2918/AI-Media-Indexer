# Resume the build

Run `uv run python -m tools.verify --resume` at session start. Make one local commit per phase with its implementation, tests, receipt and progress update. State which acceptance checks are still open in partial checkpoints. Continue to the next independent work item.

Start each continuation with BUILD.md, docs/progress.json, the relevant receipts and the Git diff. The original reset is complete. Preserve existing data, volumes and unfinished work. Recheck the last verified gate and inspect the first unverified dependency with `uv run python -m tools.brief Pnn`. Work through P39 in order, continuing independent work when live inputs are unavailable. Follow the operating rules, proof requirements and handoff format in BUILD.md. Use `uv run python -m tools.verify Pnn` and record reviewed checks with `tools.checkpoint`. A passing subset alone leaves the phase open.
