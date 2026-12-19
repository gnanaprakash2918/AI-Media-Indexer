# Local inference

The public development checkpoints are pinned by revision, file size and upstream object ID in [weights.json](../profiles/weights.json). Only explicit fetch commands contact Hugging Face. The runtime validates the files and uses local inference. No credentials, executable model repositories or weights are distributed in the source archive.

| Task | Artifact | Format | Installed bytes |
| --- | --- | --- | ---: |
| Speech | [Whisper large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) | CTranslate2 FP16, MIT | 1,621,665,983 |
| Text | [BGE-M3](https://huggingface.co/aapot/bge-m3-onnx) | ONNX FP32 dense and sparse, MIT | 2,288,348,459 |
| Image and text | [SigLIP 2 Base 224](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) | Matched ONNX FP16 towers, Apache 2.0 | 785,313,490 |

The text checkpoint preserves both dense and sparse outputs. There is no measured accuracy equivalence for a lower-bit conversion. The speech and image models prioritize a smaller local footprint. No language is qualified by the synthetic probes. The paired vector dimension is 768 and the BGE dense dimension is 1024. Do not mix the two spaces. The app keeps a single on-demand local process for comparisons per API process, releases idle encoders after five seconds and keeps only one embedding model resident per encoder process. Scores are cosine similarities.

## Windows setup

Use Python 3.12 on Windows with an NVIDIA CUDA 12 capable driver, a local Windows system voice and the generated fixture in README. Install exactly these two environments. Speech uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Its dependencies include the CPU ONNX package, which would overwrite the GPU encoder runtime in a shared environment. The provider packages contain the CUDA DLLs. The [vLLM GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) describes its Windows limitations. No separate text-generation server is needed for the current indexing steps.

```powershell
uv venv --python 3.12 .local/inference
uv pip sync --python .local/inference/Scripts/python.exe profiles/inference.lock
uv venv --python 3.12 .local/encoders
uv pip sync --python .local/encoders/Scripts/python.exe profiles/encoders.lock
uv run python -m tools.weights fetch all
uv run python -m tools.weights check all
.local/inference/Scripts/python.exe -m tools.speech_smoke
.local/encoders/Scripts/python.exe -m tools.encoder_smoke
```

For interactive use set `LOCAL_RETRIEVAL=true` in the local .env before starting the API and worker. Enable local owner mode with `AUTH_MODE=local`. Ingestion stores normalized image and transcript vectors separately. The dashboard reports counts for the active model revisions. Import and approve the synthetic recording. On Review, use **Find similar moments** with Video frames and a description such as “a solid blue screen”. Select the score to seek. Subtitles compares the latest reviewed text. When only one distinct sample exists, the UI reports that limitation. Run the additional browser test with `npm --prefix apps/web run e2e -- --config gpu/playwright.config.ts` after P07.

## Deployment boundary

Weights in .local/models are for explicit development evaluation only. Production requires separately approved manifests, license review, processor registration, hardware qualification and the acceptance matrix. The original `tools.models check --profile base` verifies deployment manifests and intentionally remains blocked. A successful `tools.weights check all` establishes file integrity only. The default locked application uses no heavyweight model dependencies. The silent fixture skips speech. Continuous recording, live, diarization, voice identity, OCR, tracking and mask models are outside the enabled local profile.
