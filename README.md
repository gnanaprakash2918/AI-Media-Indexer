# AI-Media-Indexer

High-speed, hardware-agnostic, end-to-end multimodal video indexing, person/entity tracking, speaker-diarized review, hybrid search, RAG (`vrag` + `HAVEN`), clip/redaction editing, and benchmarking platform.

- **Default VLM/LLM**: Gemma 4 via OpenAI-compatible **vLLM** (`VLLM_BASE_URL` / `VLLM_MODEL` hot-swappable at runtime — no Ollama).
- **Unified Embeddings**: Full `768-d` `google/embeddinggemma-2` in `bfloat16` / `float32` (fp16 rejected) across `fused`, `text`, `visual`, and `audio` Qdrant named vectors.
- **Named Entity & Speaker Tracking**: Continuous YOLO + ByteTrack + InsightFace (`buffalo_l`) bounding boxes (`#ef4444` red default or custom per-entity colors) + PyAnnote speaker diarization linked directly in the player.
- **Zero Auth**: Designed for fast, frictionless single-workspace deployment with no SSO, tenancy, or login gates.

---

## Quickstart (Local Dev & Full Containers)

### 1. Prerequisites
- Python 3.12 + [`uv`](https://docs.astral.sh/uv/)
- Docker & Docker Compose
- Node.js 20+ (only to rebuild `apps/web` frontend)
- `ffmpeg` & `ffprobe` on `PATH` (see [Models Guide](docs/MODELS_GUIDE.md#1-prerequisites))

### 2. Configure & Start Infrastructure
```powershell
Copy-Item .env.example .env
docker compose up -d postgres qdrant
```
*(Optional: add `--profile vlm` if running Gemma 4 via local GPU vLLM in Docker, or point `VLLM_BASE_URL` in `.env` / Settings UI to any remote OpenAI-compatible endpoint.)*

### 3. Install, Migrate & Launch
```powershell
uv sync --extra ml --dev
uv run alembic upgrade head

# Build Web UI (served automatically by FastAPI at /)
Set-Location apps/web; npm ci; npm run build; Set-Location ../..

# Terminal 1: FastAPI server + Web UI + MCP/A2A endpoints
uv run uvicorn apps.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Durable SKIP LOCKED worker (s0_proxy -> s1_core_index -> s2_enrich -> s3_hierarchy)
uv run python -m apps.worker.scheduler
```

Open `http://localhost:8000` in your browser.

### Full Docker Quickstart
```powershell
docker compose --profile full up -d --build
```
*(Runs Postgres, Qdrant, API on `:8000`, and Worker together.)*

---

## Models Setup & Pointing

See the complete step-by-step guide in **[docs/MODELS_GUIDE.md](docs/MODELS_GUIDE.md)**, or pre-download profile models via:

```powershell
# Preview downloads + print .env overrides
uv run python scripts/download_models.py --profile balanced-gpu --dry-run

# Download locally into ./models
uv run python scripts/download_models.py --profile balanced-gpu --models-dir ./models
```

---

## CLI, MCP, Tests & Benchmarks

```powershell
# CLI workflows
uv run python -m apps.cli ingest path/to/videos --domain general
uv run python -m apps.cli search "red car crossing gate" --limit 10
uv run python -m apps.cli ask "Who spoke at the podium and what did they show?" --mode haven
uv run python -m apps.cli mcp

# Evaluation & 100-hour Scale / MRL+INT8 Pareto Benchmark
uv run python -m eval.run --mode dry-run
uv run python -m eval.run --mode scale --hours 100

# Full unit + Postgres/Qdrant integration + chaos test suite
$env:RUN_PG_TESTS="1"; uv run pytest -v
```
