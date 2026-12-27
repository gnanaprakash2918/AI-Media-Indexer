# All-media search during publication

The first page of a Fast search may compare frame candidates after releasing its database transaction. If the library publishes a new index during that interval, the server can detect a changed generation even though the session and permissions are unchanged.

On that specific conflict it opens a new transaction, rechecks the actor and policy epoch, clears provisional results through a `restart` event and repeats retrieval once. A second publication ends the request. A changed actor, access denial, edited evidence, stale continuation or client cancellation cannot use the restart. Never reuse the first ranking to answer a later generation.

## Reproduce the browser check

Use a new, empty PostgreSQL database with its own `DATABASE_URL` and a separate empty `MEDIA_ROOT`. Set `PROFILE=fixture`, `AUTH_MODE=local`, `OBJECT_BACKEND=local`, `LOCAL_RETRIEVAL=true`, `CLIP_MODEL=gemma` and `INDEXER_ISOLATED_MODEL_TEST=1` only for the test process. The local encoders, clip model and multimodal reranker must already be installed. No personal recordings are needed. Generate the lantern fixture with `uv run python -m tools.make_fixture --out .local/fixtures` if absent.

1. Run `uv run alembic upgrade head` and `uv run python -m tools.seed`.
2. In `apps/web`, run `node node_modules/@playwright/test/cli.js test --config=gpu/playwright.config.ts allMedia`.
3. Inspect both timings. The test uploads two generated clips and submits the same All media search twice with no recording or channel filter. It checks the stream through the final event, model comparison, generation and UI completion. The second submission can still incur cold model loading. Encoder weights expire after five idle seconds and the frame comparator after thirty seconds.

The original HTTP 409 was not traced to a specific concurrent writer. The [regression suite](../tests/test_p22_rerank.py) separately injects generation changes and permission failures. Do not infer that every 409 is retryable. To reproduce those cases run `uv run python -m tools.verify P22`.
