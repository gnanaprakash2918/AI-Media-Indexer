# Local inference

The speech and retrieval checkpoints are pinned by revision, file size and upstream object ID in [weights.json](../profiles/weights.json). Only explicit fetch commands contact Hugging Face. The runtime validates the files and uses local inference. No credentials, executable model repositories or weights are distributed in the source archive.

| Task | Artifact | Format | Installed bytes |
| --- | --- | --- | ---: |
| Speech | [Whisper large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) | CTranslate2 FP16, MIT | 1,621,665,983 |
| Text | [BGE-M3](https://huggingface.co/aapot/bge-m3-onnx) | ONNX FP32 dense and sparse, MIT | 2,288,348,459 |
| Image and text | [SigLIP 2 Base 224](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) | Matched ONNX FP16 towers, Apache 2.0 | 785,313,490 |

The text checkpoint preserves both dense and sparse outputs. There is no measured accuracy equivalence for a lower-bit conversion. The speech and image models prioritize a smaller local footprint. No language is qualified by the synthetic probes. The paired vector dimension is 768 and the BGE dense dimension is 1024. Do not mix the two spaces. The app keeps a single on-demand local process for comparisons per API process, releases idle encoders after five seconds and keeps both encoders resident across requests when GPU memory permits. Before loading the second encoder, it checks for 3840 MiB free for text or 2400 MiB for image. Unavailable telemetry selects one resident encoder. Scores are cosine similarities.

## Windows setup

Use Python 3.12 on Windows with an NVIDIA CUDA 12 capable driver, a local Windows system voice and the generated fixture in README. Install the two environments below for speech and retrieval. Speech uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Its dependencies include the CPU ONNX package, which would overwrite the GPU encoder runtime in a shared environment. The provider packages contain the CUDA DLLs. The [vLLM GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) describes its Windows limitations. No separate text-generation server is needed for the current indexing steps.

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

## Optional local tracking

For reviewed synthetic video, [install the tracking processors](ui.md#optional-model-setup-on-windows) in their own environments. The **Faces & voices** tool uses YuNet for appearances and pyannote segmentation with ERes2Net for anonymous voice clusters. **Tracking & masks** uses [SAM 2.1 Tiny](ui.md#install-the-optional-mask-processor-on-windows) for prompted object segmentation. The five pinned SAM files occupy 155,915,242 bytes. Verify them with `uv run python -m indexer.providers.mask`. The worker creates a local model process when a run starts. Scene detection compares downscaled frames locally and requires no additional weights.

## Deployment boundary

Weights in .local/models are for explicit development evaluation only. Production requires separately approved manifests, license review, processor registration, hardware qualification and the acceptance matrix. The original `tools.models check --profile base` verifies deployment manifests and intentionally remains blocked. A successful `tools.weights check all` establishes file integrity only. The default locked application uses no heavyweight model dependencies. The silent fixture skips speech. Live capture, voice identity, verified active-speaker association, OCR and protective export remain outside the enabled local profile.

### Reproduce the paired encoder test

With local retrieval enabled in the fixture profile, run `uv run python -m tools.fusion_bench` on the installed checkpoints. This generates 32 seconds of H.264 with a four-second blue interval, encodes 33 visual samples, then encodes a visual question and two text strings three times in immediate succession. The script checks the winning timestamp after each pair. On the RTX 4060 Laptop GPU with 8188 MiB, the following single runs used the same model revisions and input.

| Implementation | Visual index (s) | First pair (s) | Second pair (s) | Third pair (s) | Best blue frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| e3565d1 | 7.215 | 11.173 | 11.313 | 11.715 | 16.000 s |
| Keep both when memory allows | 7.611 | 11.822 | 0.045 | 0.035 | 16.000 s |

This measures encoder time. Database search, user interface latency, sustained indexing under load and language accuracy need separate evaluation. The cold runs were slightly slower here. The gain applies to repeated queries within the idle period. Within one video the worker shares inference for byte-identical model inputs in adjacent batches, retaining the timestamp and embedding for each sample. The unit test checks that five occurrences of two distinct images require two inputs and that a new video starts with no reuse.

### Visible text on reviewed local video

Install the separate CPU environment from the repository root on Windows.

```powershell
uv venv --python 3.12 .local/ocr
uv pip sync --python .local/ocr/Scripts/python.exe profiles/ocr.lock
```

The RapidOCR wheel bundles the detector, orientation classifier and recognizer. The worker checks the SHA-256 of all three ONNX files before loading them. Combined size is 16,189,007 bytes. These models are intended for Chinese and English text. Script and language coverage remain unqualified. The stored language is undetermined.

In **Tracking & masks** choose a reviewed non-personal video and use **Index screen text**. A separate purpose review covers this stage. The scanner checks for changes on every decoded frame and samples roughly twice per second with extra samples at abrupt changes. It can miss short displays, small lettering and stylized fonts. Only identical input images reuse recognition within the current window. The worker stores the displayed string, normalized label, source polygon, sample tick, time base and model confidence. A line spans consecutive positive samples, with uncertain boundaries between samples. It is never treated as a transcript or a command.

Search **All media** for a term such as `orbit` to include recognized labels. Use `screen text with orbit` for a dedicated list of text clips or `screen text` to browse them. A visual embedding contributes to an OCR result only when it is sampled at the first recognized tick in the same recording. Clip access and recognition require the current policy. The local job uses five-minute windows, caps detections per window at 20,000 and per job at 100,000 and fails on overflow. Long recordings still require resumable publication.

### Scoring throughput check

Run `uv run python -m tools.score_bench` to compare the previous one-vector-at-a-time text scoring loop with the current 128-row batches. On this development machine a fixed set of 8,192 random unit vectors of dimension 1,024 took a median 523.062 ms with the scalar loop and 28.186 ms with batches across five alternating trials. The first 20 ranks matched in order. The largest absolute score difference was 4.10 × 10⁻⁸. Chromium tests were active on the same host during measurement. This isolates in-memory scoring and validation. It excludes database reads, loading a model, embedding a query and playback. Synthetic random inputs cannot measure language accuracy or semantic relevance.
