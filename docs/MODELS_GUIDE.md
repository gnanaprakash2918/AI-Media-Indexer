# Model Download & Pointing Guide

AI-Media-Indexer uses a **lean, modular model stack** with zero lock-in to any single device or provider:

| Role | Default Model | Env / Setting Key | Adapter | Notes |
| --- | --- | --- | --- | --- |
| **VLM & Reasoning LLM** | `google/gemma-4-12b` (or `27b`) | `VLLM_BASE_URL`, `VLLM_MODEL`, `VLLM_API_KEY` | `VLLMGemmaClient` | OpenAI-compatible API; **hot-swappable at runtime** |
| **Multimodal Embeddings** | `google/embeddinggemma-2` | `EMBEDDING_MODEL`, `EMBEDDING_DIM=768`, `EMBEDDING_DTYPE=bfloat16` | `EmbeddingGemma2Adapter` | Must be `bfloat16` or `float32` (**never `fp16`**) |
| **Speech ASR** | `large-v3-turbo` (`small` on CPU) | `ASR_MODEL` | `FasterWhisperASRAdapter` | CTranslate2 + Silero VAD |
| **Tamil / Indic Speech Refine** | `ai4bharat/indicconformer_stt_ta` | `ENABLE_TAMIL_INDIC_ROUTER` | `FasterWhisperASRAdapter` | Triggered only on Tamil/Indic audio |
| **Speaker Diarization** | `pyannote/speaker-diarization-3.1` | `ENABLE_DIARIZATION`, `HF_TOKEN` | `PyAnnoteDiarizerAdapter` | Gated HF repo; falls back to energy turns if absent |
| **Person / Face Tracking** | `yolov8n.pt` + InsightFace `buffalo_l` | `ENABLE_ENTITY_TRACKING` | `YoloInsightFaceTracker` | ByteTrack + 512-d ArcFace embeddings |
| **On-Screen OCR** | `rapidocr-onnxruntime` | `ENABLE_OCR` | `RapidOCRAdapter` | Changed-frame selective ONNX OCR |

---

## 1. Prerequisites

1. **FFmpeg & FFprobe** (required for media probing, VFR proxy generation, audio extraction, clipping & redaction):
   - **Windows**: `winget install Gyan.FFmpeg` (restart terminal and verify `ffmpeg -version` & `ffprobe -version`).
   - **Ubuntu/Debian**: `sudo apt-get update && sudo apt-get install -y ffmpeg`
   - **macOS**: `brew install ffmpeg`

2. **Install ML dependencies** (API + lightweight tests do not require Torch, full ML workers do):
   ```powershell
   uv sync --extra ml --dev
   ```

3. **Hugging Face Token** (required for gated repos: `google/gemma-4-*`, `google/embeddinggemma-2`, and `pyannote/speaker-diarization-3.1`):
   - Visit each repo page on Hugging Face and click **Agree and access repository**:
     - `https://huggingface.co/google/gemma-4-12b` (or `gemma-4-27b` / `gemma-4-E4B-it`)
     - `https://huggingface.co/google/embeddinggemma-2`
     - `https://huggingface.co/pyannote/speaker-diarization-3.1` AND `https://huggingface.co/pyannote/segmentation-3.0`
   - Export your token:
     ```powershell
     $env:HF_TOKEN="hf_your_token_here"
     ```
     ```bash
     export HF_TOKEN="hf_your_token_here"
     ```

---

## 2. One-Command Model Download & Verification

Inspect what your chosen hardware profile needs without downloading anything yet:

```powershell
uv run python scripts/download_models.py --profile balanced-gpu --dry-run
```

Download into a self-contained `./models/` folder (easy to inspect, copy to air-gapped servers, or mount into Docker):

```powershell
# Local GPU server (skip VLM if pointing to an external vLLM server)
uv run python scripts/download_models.py --profile balanced-gpu --models-dir ./models

# Remote VLM / API setup (downloads embeddings, ASR, tracking, diarization, OCR locally)
uv run python scripts/download_models.py --profile balanced-gpu --models-dir ./models --skip-vlm
```

Or download directly into the standard Hugging Face cache (`~/.cache/huggingface`):

```powershell
uv run python scripts/download_models.py --profile max-accuracy --use-hf-cache
```

Verify local model folders + `ffmpeg` + `HF_TOKEN`:

```powershell
uv run python scripts/download_models.py --profile balanced-gpu --models-dir ./models --verify-only
```

---

## 3. Downloading & Running Gemma 4 via vLLM (or Pointing Another URL)

### Option A: Docker Compose vLLM (Recommended for GPU Servers)

`docker-compose.yaml` includes a `vllm` service under the `vlm` profile listening on `http://localhost:8001/v1`:

```powershell
$env:HF_TOKEN="hf_your_token_here"
$env:VLLM_MODEL="google/gemma-4-12b"
docker compose --profile vlm up -d
```

To point Docker vLLM at a **pre-downloaded local directory** (e.g. `./models/vlm-12b`):
1. Mount `./models:/models` under `vllm.volumes` or copy weights into the `hf_cache` volume.
2. Set `VLLM_MODEL=/models/vlm-12b` in `.env`.

### Option B: Standalone vLLM on Linux / WSL2

```bash
pip install vllm
export HF_TOKEN="hf_your_token_here"

# Balanced GPU (single 24GB GPU)
vllm serve google/gemma-4-12b \
  --host 0.0.0.0 --port 8001 \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192

# Max Accuracy (multi-GPU / 80GB A100/H100)
vllm serve google/gemma-4-27b \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 --port 8001 \
  --dtype bfloat16 \
  --enable-prefix-caching
```

### Option C: Pointing ANY OpenAI-Compatible Endpoint (Zero Restart Hot-Swap)

Because `VLLMGemmaClient` accepts any OpenAI `/v1/chat/completions` URL, you can switch models in three ways:

1. **In `.env` (persistent default):**
   ```env
   VLLM_BASE_URL=https://your-remote-vllm-or-provider/v1
   VLLM_MODEL=google/gemma-4-27b
   VLLM_API_KEY=sk-your-key-if-required
   ```
   Supported targets include remote vLLM servers, SGLang, LM Studio (`http://localhost:1234/v1`), OpenRouter (`https://openrouter.ai/api/v1`), Together AI, or Gemini's OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai`).

2. **In the Web UI (`Settings` tab):**
   Update **vLLM / LLM Base URL**, **Model Name**, and optional **API Key**, then click **Save Settings**. Takes effect immediately with zero restart.

3. **Via HTTP API:**
   ```bash
   curl -X PATCH http://localhost:8000/api/v1/system/settings \
     -H "Content-Type: application/json" \
     -d '{
       "vllm_base_url": "http://gpu-box.lan:8001/v1",
       "vllm_model": "google/gemma-4-27b",
       "vllm_api_key": ""
     }'
   ```

---

## 4. Downloading & Pointing Local Pipeline Models

### EmbeddingGemma 2 (`google/embeddinggemma-2`)
- **Rule:** Never set `EMBEDDING_DTYPE=fp16`. Always keep `bfloat16` (CUDA GPUs) or `float32` (CPUs), and `EMBEDDING_DIM=768` for maximum retrieval accuracy.
- **Download locally & point:**
  ```powershell
  huggingface-cli download google/embeddinggemma-2 --local-dir ./models/embed
  ```
  Then in `.env`:
  ```env
  EMBEDDING_MODEL=./models/embed
  EMBEDDING_DIM=768
  EMBEDDING_DTYPE=bfloat16
  ```

### Faster-Whisper (`large-v3-turbo` / `small`) + Tamil/Indic Router
- By default, `ASR_MODEL=large-v3-turbo` downloads CTranslate2 weights automatically into Hugging Face cache on first run.
- To pre-download into a local folder:
  ```powershell
  huggingface-cli download Systran/faster-whisper-large-v3-turbo --local-dir ./models/asr-turbo
  huggingface-cli download ai4bharat/indicconformer_stt_ta --local-dir ./models/asr-indic-ta
  ```
  Then in `.env`:
  ```env
  ASR_MODEL=./models/asr-turbo
  ENABLE_TAMIL_INDIC_ROUTER=true
  ```

### PyAnnote Speaker Diarization (`pyannote/speaker-diarization-3.1`)
- Ensure `HF_TOKEN` is exported in the environment where the **worker** runs:
  ```powershell
  $env:HF_TOKEN="hf_your_token_here"
  ```
- If `pyannote.audio` is omitted or `HF_TOKEN` is unset, `PyAnnoteDiarizerAdapter` cleanly falls back to energy-based speech turn segmentation so indexing never crashes.

### YOLO + ByteTrack & InsightFace (`buffalo_l`)
- **YOLOv8n**: downloads `yolov8n.pt` automatically on first run (or placed in `./models/yolo/yolov8n.pt` by `scripts/download_models.py`).
- **InsightFace `buffalo_l`**: cached at `~/.insightface/models/buffalo_l` (or override via `INSIGHTFACE_HOME=./models/insightface`). If InsightFace is absent, ByteTrack still tracks continuous bounding boxes across frames.

### RapidOCR (`rapidocr-onnxruntime`)
- Lightweight ONNX detection + recognition models download automatically into Python site-packages / cache on first run. Disable with `ENABLE_OCR=false` if not needed.
