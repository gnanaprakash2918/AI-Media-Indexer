# Set up and switch local models

Run [the setup script](../tools/setup_models.py) in PowerShell from the repository root. The subtitle demo works without model downloads. For local speech recognition, image search, text search and reranking, start with the `core` group.

## Reduce model disk usage on Windows

With the API and workers stopped, use the following commands on an NTFS drive. Choose installed model groups or individual names. Use `all` only if every group is installed.

```powershell
uv run python -m tools.setup_models compact core
uv run python -m tools.setup_models check core
```

The first command checks the selected manifests before writing. It uses Windows XPRESS16K compression on files of at least 1 MiB that appear compressible. It skips shared hard links and files outside the model directory, checks each processed file against its pinned digest and reports disk usage. Model precision, search settings, indexed vectors and sampling remain unchanged. The size shown in Explorer can stay the same. Check **Size on disk** for the difference. Decompression can affect cold model loading.

To reverse the change, make room for the original sizes and run `uv run python -m tools.setup_models expand core` with the same selection. Neither command downloads weights.

## First installation on Windows

1. Follow [First run](../RUN.md#first-run) through fixture generation. Use Python 3.12 and an NVIDIA driver that supports CUDA 12. Allow about **4.72 GB** for the four core models, plus space for two Python environments.
2. Review the [model sources and terms](models.md#local-inference) for your use. Let any active jobs finish, then stop the API and worker.
3. Preview the destinations, install the models and verify their contents.

```powershell
uv run python -m tools.setup_models plan
uv run python -m tools.setup_models install --with-runtime
uv run python -m tools.setup_models check
```

Look for `Verified` next to `speech`, `image`, `text_index` and `reranker`. Repeating the installation reuses files whose hashes match. The Windows-only `--with-runtime` flag uses the package locks to set up `.local/inference` for speech and `.local/encoders` for search. Keeping these separate prevents conflicts between their ONNX packages.

To test inference on generated inputs, run both checks below. The speech check uses a Windows system voice. The encoder check uses the generated `lantern.mp4` fixture.

```powershell
.\.local\inference\Scripts\python.exe -m tools.speech_smoke
.\.local\encoders\Scripts\python.exe -m tools.encoder_smoke
```

Expect `exact_normalized` to be true, the text result to have `nearest` equal to `0`, and the image result to have `nearest_ms` equal to `4000`. Then [start the studio](../RUN.md#start-the-studio) and open **Settings**. Use `PROFILE=fixture`, `AUTH_MODE=local` and `LOCAL_RETRIEVAL=true` for local search.

## Local model controls

In the local checkout, open **Settings** and find **Local models**. Pick a task and model or paste its listed release URL. URLs identify approved entries in the catalog. The server downloads only the revisions recorded in the checkout. Review the linked projects and their terms before using **Download weights**. One installation or switch can run at a time. Keep the API running during a download. The installer checks file digests and preserves conflicting files. Python runtimes, private weights and separately licensed ArcFace files still need the setup steps below.

**Use this model** verifies the dependencies for clip, face or speaker processing and saves the choice in the local `.env` for every library. Exported environment variables take priority. Restart the API and worker together to apply. Refresh clip embeddings after changing the clip encoder. Use automatic grouping to revisit eligible anonymous tracks. Existing reviewed names and recorded evidence remain unchanged by the switch. To undo a switch, choose the previous configuration and restart both processes.

## Choose models

Select a group or list individual names after `plan`, `install` or `check`. Omitting the names selects `core`. `plan all` lists the destinations without changing anything. `install all` downloads the standard weights. Optional features need the separate runtimes linked below.

| Selection | Included models | Destination under `.local/models` | Runtime setup |
| --- | --- | --- | --- |
| `core` | `speech`, `image`, `text_index`, `reranker` | `<name>/<revision>/` | [Windows core](#first-installation-on-windows) |
| `tracking` | `object`, `sound`, `comparison` (SFace and YuNet), `edgeface`, `voice` (ERes2Net), `wespeaker` | `people/` | [People](ui.md#optional-model-setup-on-windows) and [EdgeFace](ui.md#enable-edgeface-base-on-windows) |
| `clips` | `clip-gemma`, `clip-qwen`, `clip-rerank` | `clips/<model>/<revision>/` | [Clip search](models.md#local-video-clip-embeddings) |
| `rag` | Qwen3-VL for Ask AI | `qwen3-vl-2b/` | [Ask AI](models.md#ask-ai-and-corrective-retrieval) |
| `mask` | SAM 2.1 Tiny | `sam2-tiny/` | [Masks](ui.md#install-the-optional-mask-processor-on-windows) |
| `all` | All five groups above | All destinations above | Set up each required runtime separately |

To install speech alone, use `uv run python -m tools.setup_models install speech --with-runtime`. For tracking and masks, run the following after preparing their runtimes.

```powershell
uv run python -m tools.setup_models plan all
uv run python -m tools.setup_models install tracking mask
uv run python -m tools.setup_models check tracking mask
```

Three optional features have separate installation requirements.

- [OCR](models.md#visible-text-on-reviewed-local-video) ships its weights inside a Python package.
- [Gated pyannote](models.md#speaker-models-on-windows) needs its own authorized installer.
- [Query-decompose face grouping](models.md#query-decompose-face-grouping) requires an authorized `buffalo_l` copy. Use `uv run python -m tools.setup_models install buffalo_l --from-dir 'E:\buffalo_l'` to verify and place `det_10g.onnx` and `w600k_r50.onnx` in `$HOME\.insightface\models\buffalo_l`.

## Import weights offline

Use `--from-dir` to copy pinned files from another machine. The directory can be a copy of `.local/models`, a folder with subdirectories named for each selection, or a single model folder with its nested filenames intact. Replace the example path with your own.

```powershell
uv run python -m tools.setup_models install core --from-dir 'E:\models'
uv run python -m tools.setup_models check core
```

The importer never falls back to a download. `--from-dir` and `--with-runtime` are mutually exclusive. Prepare the Python packages separately on an offline machine. For a different checkpoint, use [a compatible local replacement](#use-a-local-checkpoint).

## Switch models

Wait for active jobs to finish and stop both processes. Install the desired files, then select the model. For example, with `core` and the clip runtime ready, switch to Qwen and keep the existing Gemma files.

```powershell
uv run python -m tools.setup_models install clip-qwen clip-rerank
uv run python -m tools.setup_models swap clip qwen
```

The script checks the required files before updating the corresponding setting in `.env`. An exported shell variable takes precedence over `.env`.

| Command | Choices | Setting |
| --- | --- | --- |
| `swap clip` | `gemma`, `qwen`, `off` | `CLIP_MODEL` |
| `swap voice` | `auto`, `hybrid`, `wespeaker`, `eres2net` | `VOICE_GROUPING` |
| `swap face` | `main`, `hybrid`, `query-decompose` | `FACE_GROUPING` |

To switch back, repeat `swap` with the previous choice. For example, `uv run python -m tools.setup_models swap clip off` disables clip search and retains the weights.

### Use a local checkpoint

Choose a trusted checkpoint that matches the existing adapter. The folder must contain every file listed for that channel in [weights.json](../profiles/weights.json), including tokenizer and preprocessing files. Check the source and license independently and replace the sample approval reference with your own.

```powershell
uv run python -m tools.setup_models swap speech 'E:\models\my-whisper' --license-ref 'local-review-42'
uv run python -m tools.setup_models check speech
```

| Channel | Compatible model interface |
| --- | --- |
| `speech` | Multilingual CTranslate2 Whisper |
| `image` | Matched SigLIP 2 text and image towers, 224-pixel input, 768 dimensions |
| `text_index` | BGE-M3 with 1,024-dimensional dense vectors and sparse outputs |
| `reranker` | MiniLM ONNX cross-encoder with a single score per pair |

The script copies only the expected files into a separate revision directory. It verifies SHA-256 hashes before updating `.local/model-overrides.json`. Back up that file with `.local/models`. Hashes establish file integrity. Run inference with the replacement to confirm compatibility.

### Restore the original checkpoint

If the original is still installed, run `uv run python -m tools.setup_models swap speech default`. If it is missing, stage it first. The same sequence works for `image`, `text_index` and `reranker`.

```powershell
uv run python -m tools.setup_models install speech --defaults
uv run python -m tools.setup_models swap speech default
uv run python -m tools.setup_models check speech
```

**After any switch**, restart the API and worker. [Reindex recordings](../RUN.md#reindex-a-saved-video) for a new image, text or clip encoder. Each encoder revision has its own vector space. A speech change affects future transcriptions and preserves existing transcripts.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `Existing file differs` | The installer preserved the file. Inspect it, move it aside if appropriate and retry the affected model. |
| `Missing` during `check` | Use `plan` for the same selection, then install the missing model or provide its offline folder. |
| `check` passes but a feature is unavailable | Confirm its Python runtime and local settings, then restart both processes. Inspect **Settings** again. |
| `Model selection changed` | Restart both processes so they use the same model revisions. |
| No hits after switching encoders | Check the selected model and [reindex the video](../RUN.md#reindex-a-saved-video). |

Run `uv run python -m tools.setup_models --help` for command examples. This guide covers [local development](models.md#deployment-boundary). Production uses separate approved manifests.
