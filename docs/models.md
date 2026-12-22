# Local inference

The speech and retrieval checkpoints are pinned by revision, file size and upstream object ID in [weights.json](../profiles/weights.json). Only explicit fetch commands contact Hugging Face. The runtime validates the files and uses local inference. No credentials, executable model repositories or weights are distributed in the source archive.

| Task | Artifact | Format | Installed bytes |
| --- | --- | --- | ---: |
| Speech | [Whisper large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) | CTranslate2 FP16, MIT | 1,621,665,983 |
| Text | [BGE-M3](https://huggingface.co/aapot/bge-m3-onnx) | ONNX FP32 dense and sparse, MIT | 2,288,348,459 |
| Image and text | [SigLIP 2 Base 224](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) | Matched ONNX FP16 towers, Apache 2.0 | 785,313,490 |
| Second-pass text ranking | [MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | ONNX QUInt8 AVX2 CPU, Apache 2.0 | 23,912,112 |

The text checkpoint preserves both dense and sparse outputs. There is no measured accuracy equivalence for a lower-bit conversion. The speech and image models prioritize a smaller local footprint. No language is qualified by the synthetic probes. The paired vector dimension is 768 and the BGE dense dimension is 1024. Do not mix the two spaces. The app keeps a single on-demand local process for comparisons per API process, releases idle encoders after five seconds and keeps both encoders resident across requests when GPU memory permits. Before loading the second encoder, it checks for 3840 MiB free for text or 2400 MiB for image. Unavailable telemetry selects one resident encoder. Encoder similarity scores use cosine similarity. The [reranker](evaluation.md#local-second-pass-ranking) runs on the CPU and adds a separate relevance score.

## Windows setup

Complete [First run](../RUN.md#first-run) through fixture generation. Use Python 3.12 on Windows with an NVIDIA CUDA 12 capable driver. The speech smoke test also uses a local Windows system voice. Review each model's terms and obtain permission for your use before installation. Run the following from the repository root with the API and worker stopped.

```powershell
uv run python -m tools.setup_models plan
uv run python -m tools.setup_models install --with-runtime
uv run python -m tools.setup_models check
.local/inference/Scripts/python.exe -m tools.speech_smoke
.local/encoders/Scripts/python.exe -m tools.encoder_smoke
```

For interactive use set `LOCAL_RETRIEVAL=true` in the local .env before starting the API and worker. Enable local owner mode with `AUTH_MODE=local`. Ingestion stores normalized image and transcript vectors separately. The dashboard reports counts for the active model revisions. Import and approve the synthetic recording. On Review, use **Find similar moments** with Video frames and a description such as “a solid blue screen”. Select the score to seek. Subtitles compares the latest reviewed text. When only one distinct sample exists, the UI reports that limitation. Run the additional browser test with `npm --prefix apps/web run e2e -- --config gpu/playwright.config.ts` after P07.

## Choose models

`plan` shows the destinations without making changes. `install` retrieves the pinned files and checks their hashes. It reuses matching files and stops on a conflicting file in that model's folder. Move the conflicting file aside after inspecting it, then rerun the same command. `check` verifies installed files offline and exits with a failure if any selected file is missing or altered. Run the smoke tests above to exercise inference.

The default group is `core`. On Windows, `--with-runtime` creates or updates only the selected core environments from the package locks. It keeps [faster-whisper](https://github.com/SYSTRAN/faster-whisper) in `.local/inference` and the GPU encoders in `.local/encoders` so their ONNX packages stay separate. Without this flag, installation handles weights only.

| Selection | What it places | Runtime |
| --- | --- | --- |
| `core` | `speech`, `image`, `text_index`, `reranker` under `.local/models/<name>/<revision>` | Windows setup above |
| `tracking` | `object`, `sound`, `comparison` (SFace and YuNet), `edgeface`, `voice` (ERes2Net), `wespeaker` under `.local/models/people` | [People](ui.md#optional-model-setup-on-windows) and [EdgeFace](ui.md#enable-edgeface-base-on-windows) |
| `clips` | `clip-gemma`, `clip-qwen`, `clip-rerank` under `.local/models/clips` | [Video clips](#local-video-clip-embeddings) |
| `rag` | Qwen3-VL under `.local/models/qwen3-vl-2b` | [Ask AI](#ask-ai-and-corrective-retrieval) |
| `mask` | SAM 2.1 under `.local/models/sam2-tiny` | [Masks](ui.md#install-the-optional-mask-processor-on-windows) |
| `all` | All five groups above | Each environment listed above |

Choose just the features you need. The following commands show alternatives.

```powershell
uv run python -m tools.setup_models plan all
uv run python -m tools.setup_models install speech --with-runtime
uv run python -m tools.setup_models install tracking mask
uv run python -m tools.setup_models install core --from-dir 'E:\models'
uv run python -m tools.setup_models check core tracking mask
```

For offline imports, point `--from-dir` at a copy of another checkout's `.local/models`, a folder with one subfolder per selection name, or an individual model folder with the original nested filenames. For a single model, specify its name. The importer never falls back to a download. The receiving machine still needs its Python environments.

[OCR](#visible-text-on-reviewed-local-video) ships inside a Python package. [Gated pyannote](#speaker-models-on-windows) uses its own authorized installer. For [query-decompose face grouping](#query-decompose-face-grouping), import only the two approved files with `uv run python -m tools.setup_models install buffalo_l --from-dir 'E:\buffalo_l'`. This writes to the user's InsightFace directory. These three special cases stay outside `all`.

## Switch models

Let active jobs finish and stop both the API and worker. To change an existing selection, install its assets first. For example, after setting up core and the [clip runtime](#local-video-clip-embeddings), switch to Qwen with these commands.

```powershell
uv run python -m tools.setup_models install clip-qwen clip-rerank
uv run python -m tools.setup_models swap clip qwen
```

The switch checks the required files before updating one setting in the existing `.env`. Shell environment variables take precedence. Choose `clip` with `gemma`, `qwen` or `off`, `voice` with `auto`, `hybrid`, `wespeaker` or `eres2net`, or `face` with `main`, `hybrid` or `query-decompose`. The optional runtimes above are still required.

For a compatible local replacement, supply a complete folder matching the filenames for that channel in [weights.json](../profiles/weights.json). Verify the source and license independently. Replace the example reference with your own approval reference. Only the expected files are copied. The tool calculates SHA-256 hashes, verifies the copy and then saves the selection in the ignored `.local/model-overrides.json`. Keep this file together with your models when backing up.

```powershell
uv run python -m tools.setup_models swap speech 'E:\models\my-whisper' --license-ref 'local-review-42'
uv run python -m tools.setup_models check speech
```

The replacement must implement the existing adapter's inputs and outputs. Speech requires multilingual CTranslate2 Whisper, image search requires matched 224-pixel SigLIP towers with 768 dimensions, text search requires BGE dense (1024) and sparse outputs, and reranking requires the MiniLM ONNX interface. Hashes identify the local files. They cannot prove model compatibility or establish trust. Test inference before using new weights on recordings.

The original weights stay in place. To roll back, run `uv run python -m tools.setup_models swap speech default`. If the original files are missing, stage them first with `uv run python -m tools.setup_models install speech --defaults`. The same commands work for `image`, `text_index` and `reranker`.

Restart both processes after a switch. [Reindex recordings](../RUN.md#reindex-a-saved-video) for each new image, text or clip encoder. Each revision has a separate vector space. Changing speech affects future transcriptions and preserves existing transcripts.

## Optional local tracking

For reviewed synthetic video, [install the tracking processors](ui.md#optional-model-setup-on-windows) in their own environments. The **Faces & voices** tool uses YuNet for detection and landmark alignment. Automatic grouping runs SFace and DBSCAN first. [Install EdgeFace Base](ui.md#enable-edgeface-base-on-windows) to connect repeated appearances in the second pass. Speaker grouping uses [local speaker models](#speaker-models-on-windows). The app checks every interval for collisions. Automatic groups are capped at 1,000 tracks. Review [group controls](ui.md#automatic-face-and-voice-groups) for corrections.

**Tracking & masks** uses [SAM 2.1 Tiny](ui.md#install-the-optional-mask-processor-on-windows) for prompted object segmentation. The five pinned SAM files occupy 155,915,242 bytes. Verify them with `uv run python -m indexer.providers.mask`. The worker creates a local model process when a run starts. Scene detection compares downscaled frames locally and requires no additional weights.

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

## Ask AI and corrective retrieval

The optional [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) worker runs locally in the existing Windows PyTorch environment. The checkpoint has 4,255,140,312 bytes of weights. The repository stores a revision and SHA-256 digest for each file in `profiles/rag.json`. Model files stay under the ignored `.local/models/qwen3-vl-2b` directory.

Use the Python 3.12 environment from the [tracking setup](ui.md) or create it once with the commands below. Skip the first three commands if that environment is already installed. Run from the repository root. Only installation needs network access.

```powershell
uv venv --python 3.12 .local/masks-gpu
uv pip install --python .local/masks-gpu/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0
uv pip install --python .local/masks-gpu/Scripts/python.exe transformers==5.27.1 pillow==13.0.0 numpy==2.5.5 safetensors==0.8.0
uv run python -m tools.local_rag install
uv run python -m tools.local_rag check
```

Enable local retrieval with the local owner, fixture profile and local object store. Install SigLIP 2 and BGE-M3 as above for frame and multilingual text similarity. Start the updated API from this checkout. Settings reports the files detected. Each generation process rechecks all hashes and requires at least 5050 MiB of free CUDA memory before loading. It uses BF16 when supported and FP16 otherwise. Each API process admits one generation session at a time. It closes the child at the end of the request, including a timeout. This bounds GPU residency at the cost of a cold start for each new question. A failed load or invalid output leaves the permitted candidates available for manual review.

The endpoint `POST /api/v1/libraries/{library_id}/agent/query` uses a closed plan and reads existing authorized projections. Exact quotes, neighboring captions, named tracks and ordered phrases have deterministic routes. For other questions the server combines the available lexical, semantic, OCR and visual rankings. It selects up to nine candidates per pass. At most three new indexed images enter a pass, each decoded at the cited tick and scaled to a maximum edge of 512 pixels. Text longer than 420 characters stays out of model input. The server never sends a full recording to the model. A paired scene must fall inside the requested literal caption interval. Captions are excluded from that picture check.

The versioned prompts and output schemas are in `src/indexer/providers/prompts/rag_v1.py`. The answer must select an existing source. Text answers must occur verbatim and display the whole cue to preserve context. Visual descriptions are interpretations of a sampled still. A separate call to the same model checks the proposed answer against the single cited source. These checks can share model errors. If support is missing, the model can suggest one alternate query and a channel within the original scope. Fallback uses a focused keyword. The server combines both rankings and tests against the original question. It rechecks permissions, the publication generation, source revision and applicable cue or frame before delivery. No model can change a library, recording, timestamp, permission or access an external tool.

The GPU tests in `apps/web/gpu/agent.spec.ts` and `visual.spec.ts` use generated video, supplied text and a silent source. They exercise the current app and real models on disposable data. These fixtures cannot measure multilingual accuracy, full-library recall, fine-grained motion, identity, or production error rates.

## Local video clip embeddings

Use the Python 3.12 CUDA environment at `.local/masks-gpu` described above. The explicit installer checks the pinned revision and file digests from `profiles/clip_models.json`. The two encoders and the reranker together require about 10 GB of disk. Inference uses one local model per process and never downloads weights.

```powershell
uv run python -m tools.clip_models install gemma
uv run python -m tools.clip_models install qwen
uv run python -m tools.clip_models install rerank
```

The default `CLIP_MODEL=off` keeps indexing costs unchanged. Set `CLIP_MODEL=gemma` for EmbeddingGemma 2 or `CLIP_MODEL=qwen` for Qwen3-VL-Embedding-2B in the API and worker environment. Restart both processes after any active jobs finish. Local processing requires local owner mode, local storage and local retrieval. New indexing jobs sample four seconds every two seconds at one frame per second. Each sample uses the displayed frame at the half-second mark with the long edge capped at 512 pixels. A short final clip holds its last frame. Brief events can still fall between samples. Each model has a distinct revisioned space with 768 normalized components. Qwen uses the first 768 components and Gemma uses mean pooling. The original frame and transcript indexes remain available.

To compare the models, select one reviewed video by ID. Supply up to 16 queries via standard input and the known positive and negative times for the first query in milliseconds. The example uses a synthetic clip. The report includes the rank of the first window containing each time, four synthetic shape controls and elapsed encoding time. A top score by itself does not establish relevance.

```powershell
'blue square' | uv run python -m tools.clip_bench gemma --video $videoId --expected-ms 10500 --unrelated-ms 500
'blue square' | uv run python -m tools.clip_bench qwen --video $videoId --expected-ms 10500 --unrelated-ms 500
uv run python -m tools.clip_bench gemma --video $videoId --index-only --publish
```

Only `--publish` commits the chosen model's clip vectors for the selected revision. Changing the model requires its own index. Set `CLIP_MODEL=off` to stop using these vectors without deleting evidence.

## Object and sound indexing

The local worker uses the existing Windows tracking environment for both providers. From the repository root, run `uv run python -m tools.track_models install` once, then `uv run python -m tools.track_models` to check the pinned weights. Serving uses the local copies. No footage leaves the device.

| Channel | Provider and installed size | Evidence retained |
| --- | --- | --- |
| Detected objects | [OpenCV Zoo YOLOX-S](https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_yolox/README.md), 35,858,002 bytes | COCO class, detector score, upright display box, presentation tick and time base. Samples about five times per second. Class-aware association ends at cuts, gaps and ambiguity. |
| Sound events | [Sherpa-ONNX Zipformer Small](https://k2-fsa.github.io/sherpa/onnx/audio-tagging/pretrained_models.html), 91,932,865 bytes plus 14,675 bytes of labels | The full-precision AudioSet model classifies 16 kHz mono audio in three-second windows spaced up to 1.5 seconds apart. The final window follows the end of each audible run. Near-silent gaps of at least 750 ms separate runs. Overlapping labels are merged for up to 12 seconds. These are estimated windows, not precise sound boundaries. |

Object detection checks for at least 2,400 MiB of free GPU memory at the start of each window of 10 seconds or more. When available, ONNX Runtime runs the same pinned YOLOX weights on CUDA with TF32 disabled. Short windows, low memory, missing driver information and unavailable CUDA use OpenCV on CPU. A CUDA inference failure triggers a CPU retry in ONNX Runtime. Both paths retain the same sampling, preprocessing and suppression thresholds. Small rounding differences can affect predictions near a cutoff. See [worker controls](../RUN.md#tab-2--indexing-worker) and [measurements](evaluation.md#indexing-speed).

The model outputs are category suggestions. The current cutoffs of 0.45 for objects and 0.35 for sounds are implementation choices pending holdout calibration. Short events, unsupported classes, mixing and sampling can cause misses. This path uses label retrieval and temporal rank fusion. Open-vocabulary audio embeddings, arbitrary scene narration and active-speaker verification remain separate evaluation work. Automatic indexing does not create SAM masks or biometric enrollment.

## Long speech recordings

For recordings over ten minutes with known duration, the worker streams one FFmpeg decode into ten-minute blocks at 16 kHz mono. Each block includes up to five seconds of audio from its neighbors. The block containing the midpoint of each recognized word owns that word. Without word timings, the same rule applies to the entire segment. Offsets come from audio sample counts on the normalized recording timeline.

Automatic recognition can choose a language per block and stores it on each cue. An explicit language setting overrides detection. This bounds the decoded audio in memory. Text and cue metadata still accumulate. Timing jitter near a boundary, language changes inside a block, overlapping voices and drift on damaged inputs still need evaluation against human labels.


## Query-decompose face grouping

This Windows option uses the detector and recognition weights from `query-decompose` at `d85a5952ed8293c57cc95f2115364b4d1415587c`. Check the [InsightFace terms](https://github.com/deepinsight/insightface/tree/master/python-package#license). Use the supplied weights only for permitted non-commercial research or with appropriate permission. The default remains `hybrid`.

Install [the people runtime and EdgeFace](ui.md#enable-edgeface-base-on-windows). From an authorized copy of [buffalo_l](https://github.com/deepinsight/insightface/releases/tag/v0.7), place `det_10g.onnx` and `w600k_r50.onnx` in `$HOME\.insightface\models\buffalo_l`. Only these two files are needed from that pack. From the repository root, run the following in PowerShell.

```powershell
uv pip install --python .local/people/Scripts/python.exe --only-binary :all: hdbscan==0.8.44
.local/people/Scripts/python.exe -m tools.check_query_faces
```

The command verifies the pinned digests and runs a local inference and clustering check without a recording. Set one line in `.env` to `FACE_GROUPING=query-decompose`, then [restart both processes](../RUN.md#restart-after-a-clustering-update). Check the method shown in Settings. Missing dependencies select the available SFace mode. A model with a different digest cannot run. To roll back, use `FACE_GROUPING=hybrid` and restart. Switching modes leaves saved groups alone. **Cluster Faces** changes eligible groups on the selected recording. It uses existing detections so it cannot discover entirely missed faces.

- New face analysis uses SCRFD at 640 pixels and a 0.50 detection floor. The tracker stores measured boxes and source timestamps. Comparisons recheck the box, align five landmarks to a 112 pixel crop and compute ArcFace, EdgeFace and SFace descriptors locally. Ambiguous detections are withheld. A missed face on an earlier recording can be recovered using YuNet.
- Ingestion uses a chronological ArcFace gallery with a 0.55 cosine match threshold. **Cluster Faces** uses HDBSCAN with minimum cluster size 2, minimum samples 1, cosine distances and epsilon 0.30. If over half the tracks are noise, it retries with average linkage at distance 0.50. Above 4,096 tracks the gallery avoids allocating a quadratic distance matrix. Groups remain scoped to one recording. No global biometric database is created.
- Both paths retain corroborating SFace and EdgeFace matches. An isolated pair with ArcFace similarity below 0.40 is withheld when both measurements exist. Linking two established groups requires support on both sides. A second comparison checks pose variation using ArcFace and combined SFace and EdgeFace scores. Earlier automatic groups can propose a link but must pass the new comparison again. Simultaneous appearances cannot join. Manual corrections and groups with incomplete evidence remain protected.

When you run **Cluster Faces** again, an incomplete automatic group stays together and its measured members sit out the next comparison. This prevents one missing measurement from blocking a match between other groups. The second pass reuses descriptors in memory and discards them when the comparison exits.

For up to 4,096 tracks, the matcher also rechecks earlier groups with at least three consistent tracks. Each track must match its peers in all three models without counting its own vote. Two models must also support direct matches to a majority of the other tracks. The matcher compares these groups across different poses before attaching individual sightings. It checks for competing matches, simultaneous appearances and weak support across groups. A track with contradictory views may appear separately for review.

A named or manually edited group stays outside automatic clustering. To add a group you recognize, open **Clusters**, choose **Merge clusters** on the automatic group and select the named destination. Review the clips before confirming.

For an optional regression test, use the 400 pinned synthetic portraits described below.

```powershell
.local/people/Scripts/python.exe -m tools.check_query_faces .local/fixtures/synthetic-test
```

On an RTX 4060 Laptop GPU system, both paths recovered four correct groups from 12 samples in a generated FFV1 video. On 400 portraits of 15 generated identities, the combined paths recovered 5,180 of 5,180 same-identity pairs under standard lighting. After downsampling and applying simulated lighting changes to the aligned crops, the previous matcher on these same crops recovered 4,367 pairs with one wrong pair. The gallery alone recovered 1,759 and the density path with average linkage recovered 1,581. Both combined paths recovered 4,645 pairs with zero wrong pairs. Rechecking those automatic gallery memberships with **Cluster Faces** recovered 4,699 of 5,180 pairs under simulated lighting with zero wrong pairs. It retained all 5,180 under standard lighting. The regrouping test supplies the earlier memberships without exposing the identity labels to the matcher. These samples informed the changes. They measure comparisons after detection and do not establish accuracy on unseen people, crowds, or dark video.

## Face and speaker grouping checks

The default YuNet detector starts at a 640 pixel long edge. On a miss the detector can retry rotated views and then a larger frame up to 1,600 pixels. It retries immediately after losing a face and limits further retries in empty footage to once per second. Motion prediction only helps associate actual measurements in the same shot. It never fills a missing observation. Matching small faces uses the same presentation timestamp and oriented frame up to 2,560 pixels. A tiny detection requires a second landmark check in the selected region. These retries add work on difficult footage. No throughput claim is implied.

On Windows with the installed local people environment, run these in the checkout.

```powershell
.local/people/Scripts/python.exe -m tools.check_face_groups
.local/people/Scripts/python.exe -m tools.check_face_recall
.local/people/Scripts/python.exe -m tools.check_voice_groups
.local/people/Scripts/python.exe -m tools.check_voice_groups --wespeaker
```

Both checks generate disposable fixtures. The first uses a drawn avatar, foreshortening, in-plane rotation, lighting, backgrounds, glasses, scale and a simultaneous appearance exclusion. The second uses Microsoft Hazel and Zira reading different and identical phrases with changes in speech rate and added noise. Permutations reuse the same samples. These checks cannot establish performance on distinct real faces, genuine profiles, similar speakers, overlapping speech or other languages. The labels remain anonymous estimates for one recording.

### Automatic face grouping

[Google Photos describes](https://support.google.com/photos/answer/6128838?hl=en) face detection, numerical representations, similarity grouping and user review. It can also use evidence from adjacent captures and clothing. [FaceNet](https://arxiv.org/abs/1503.03832) describes embedding research. These sources do not specify the current production pipeline, weights or merge thresholds. This implementation uses local measurements and groups only within a recording. It never treats clothing, timing or voice alone as proof of a face match.

For high-resolution video the worker also checks a larger image for additional faces when it has already located a foreground subject. It maps existing landmarks into the second image and suppresses duplicates. A weak extra proposal must yield a single centered, high-confidence face after local alignment. The worker limits weak refinements to eight per frame and skips redundant probes in static scenes. The same box and time are rechecked during grouping. Rebuilding face tracks is needed to recover missing detections. This operation replaces face edits. **Cluster Faces** only compares existing observations.

The first pass follows [FaceManager on main at e92a78c](https://github.com/gnanaprakash2918/AI-Media-Indexer/blob/e92a78cd63e51feff1ab5605fb57b23884096fcd/core/processing/identity.py). That branch defines DBSCAN in the utility. Its ingestion path inserts a face without a cluster ID. This branch invokes the utility’s approach during ingestion and when you choose **Group similar**.

- YuNet proposes faces with a score threshold of 0.6, NMS of 0.3 and a top limit of 5,000. Video tracks retain the 0.8 quality check and existing frame cadence. Lower scores can suppress a successful rotated or higher-resolution retry.
- SFace receives the five measured landmarks for alignment. Each distinct sampled frame contributes one 128-dimensional, L2-normalized descriptor. Scikit-learn 1.8.0 runs Euclidean DBSCAN with `eps=0.5` and `min_samples=3`. For more than 4,096 descriptors the equivalent calculation processes neighborhoods in blocks to bound memory. A noise label never represents a shared group.
- Tracks with conflicting labels or overlapping intervals cannot form a first-pass group together. In the default `FACE_GROUPING=hybrid` mode, EdgeFace checks the groups using the same crops. Consistent groups seed the second pass. The second pass can connect repeated appearances and recover unassigned tracks. A pair of isolated tracks needs support from both encoders or agreement across separate views. Manual edits are excluded from regrouping.
- To restrict automatic grouping to the first pass, set `FACE_GROUPING=main` in `.env` before starting both services. Manual suggestions remain available. For either mode, see the [restart and regroup instructions](../RUN.md#restart-after-a-clustering-update). Comparisons run locally and do not cache reference vectors on disk.

### EdgeFace Base

The [73,084,333-byte ONNX export](https://github.com/yakhyo/edgeface-onnx/releases/tag/weights) is pinned in `tools/track_models.py`. The local process checks the digest before inference. It compares up to 16 aligned 112 × 112 RGB crops and their reflections in one batch. The original grouping runs first. For dim or strongly side-lit crops the worker adjusts the exposure and color of a second reflection, reusing the original crop descriptor. Near-black and evenly illuminated bright samples get no extra inference. A second comparison can join groups or add appearances only if it retains every member of each original group it touches. A lighting adjustment never creates an extra observation or a DBSCAN vote. The two comparisons share the original SFace measurements. CUDA can fall back to CPU with the same model. The process returns group indices, the model name and which inputs were measurable. It discards embeddings after each comparison.

The second pass starts with an EdgeFace cosine threshold of 0.54. The initial speaker thresholds are 0.70 for WeSpeaker and 0.65 for ERes2Net. Two strong matches between different views can rescue a borderline face pair. EdgeFace can reconcile separate groups with support from multiple members and a leave-one-out check for every member. If several groups are close, all competing groups must agree and have disjoint times before they can support a merge. These scores are local heuristics. They do not establish identity.

An isolated track has one additional chance to join a group of at least three. Both encoders must prefer the same destination by a margin of 0.10. The EdgeFace centroid similarity must reach 0.40 and SFace 0.45. At least two original members must support that assignment in both spaces. A conflicting view, a simultaneous appearance or an ambiguous best group stops the assignment. Representatives remain fixed during this check to prevent newly added clips from recruiting more clips.

If redetection misses an indexed face, the hybrid comparison retries the recorded region at the same time. It requires a single centered detection with confidence of at least 0.85 and a box intersection over union of at least 0.60. When the usual agreement check fails for a track with two or three measured views, each pair must score at least 0.28 in EdgeFace and 0.46 in SFace. The two endpoints of a head turn must pass independently.

The next pass looks for split groups. At least one side must have two tracks. It compares the original track vectors across the two groups, requiring median EdgeFace similarity of at least 0.45 and mean SFace similarity of at least 0.32. Each side needs two supporting tracks, or one for a singleton. Conflicting times, weak matches and incompatible close competitors can block a merge. Both sides of a proposed group merge are checked for competing matches, including later shots. The pass runs for at most 12 rounds, skips comparisons above 4,096 active groups and limits merged groups to 1,000 tracks. There is no target number of people.

Another comparison looks for matching side views in groups dominated by frontal views. Group averages nominate a destination only when both encoders favor it by clear margins. Established groups must choose each other. At least two tracks on each side, or the only track for a singleton, must have direct matches scoring at least 0.53 in EdgeFace and 0.40 in SFace on the same pairs. Overlapping times or weak group evidence block a merge. New members cannot act as witnesses in this pass.

After the strict pass, the hybrid matcher checks whether whole groups can join. The EdgeFace proposal threshold drops from 0.46 to 0.40 in this step. For ordinary proposals, the median EdgeFace score must reach 0.40, the mean SFace score 0.32 and the weighted score 0.375. Independent tracks must support the same matches in both models. The worker compares established groups before trying to add isolated tracks. This prevents an early addition from occupying a time interval that would block a stronger group match. The initial 0.54 threshold for two isolated tracks stays in place. Lowering that first threshold to 0.50 on the validation lighting sample introduced a cross-person pair and reduced the number of correct pairs.

A single weak pair can otherwise block a comparison between large groups. If a score falls below 0.17, the expanded pass requires at least four tracks on each side, at most 2% of pairs below 0.17 and at least half the pairs reaching 0.40 in EdgeFace and 0.33 in SFace. Every track needs a direct match in the other group with scores of at least 0.30 and 0.26 respectively. At least 90% of tracks on each side need two such matches. For established groups with at least 64 cross-group comparisons, the worker first prioritizes pairs that pass these coverage checks, the median EdgeFace check and the mean SFace check. This priority pass ranks by number of comparisons and does not require a weighted score. The worker checks the combined evidence again after each merge. Overlapping appearances still block a merge.

The final pass only tries unassigned tracks. A lone face measurement needs a clear first choice in both encoders, at least 0.39 EdgeFace and 0.34 SFace, and a lead of at least 0.045 over the next group in each. The same two group members must score at least 0.38 and 0.32 respectively. A weak EdgeFace comparison below 0.17 requires a group of at least six, three supporting members and no score below 0.05. Tracks with multiple observations use higher thresholds and require a group of at least three. Both lighting conditions use the same established groups. The relaxed rule cannot join entire groups. Tests with a less restrictive rule merged different generated identities.

An automatic track with exactly two measured faces can be separated when both encoders strongly disagree between the views and each view has strong matches to at least three other tracks with no shared match. It stays separate for review. Missing measurements alone continue to protect the original group. Grouping skips manually edited groups.

### Synthetic comparison

The two-face check uses a fixed foreground avatar and 50 simultaneous smaller views of that same avatar with variations in scale, brightness, roll and simulated glasses. It checks secondary detection, then groups the secondary observations separately. The original worker recovered 21 secondary faces. The additional pass recovered 38, all grouped together, without duplicate detections or foreground errors. Twelve secondary faces were still missed. This is a controlled detector test. A real profile, crowded background, different identities or an actual occlusion can change the result.

The source was [Synthetic Identity Faces by willalexm](https://huggingface.co/datasets/willalexm/synthetic-identity-faces/tree/ee3af7a4c93987f58db492149715ed6236c10729), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first 400 validation images were used for tuning. The first 400 test images represent 15 other synthetic identities with machine labels. They include variations in pose, appearance and lighting. The benchmark shuffles these images, fits them into a lossless 640 × 640 video and treats each measured appearance as a separate track. Both passes used the same boxes and aligned crops. The 27-view subset uses the first 27 filenames in sorted order before shuffling. All 27 share one machine label.

| Method | 27-view subset, largest group | Correct pairs out of 5,180 | Wrong cross-person pairs | Groups of two or more |
| --- | ---: | ---: | ---: | ---: |
| First pass with SFace and DBSCAN | 3 | 98 | 0 | 10 |
| Combined grouping at a864f64 | 27 | 5,040 | 0 | 15 |
| Combined grouping with two-encoder support for isolated views | 27 | 5,131 | 0 | 15 |
| With direct comparisons across split groups at 30db9ac | 27 | 5,152 | 0 | 15 |
| With selective light balancing and matching side views | 27 | 5,152 | 0 | 15 |
| With priority for established groups and a lower threshold | 27 | 5,152 | 0 | 15 |
| With additional support for isolated appearances | 27 | 5,152 | 0 | 15 |

All 400 portraits produced one usable detection. The latest two-model extraction took 50.22 seconds on Windows with an RTX 4060 Laptop GPU during parallel checks. This excludes video creation, initial detection and clustering. It does not measure isolated throughput. Dim or side-lit faces can require one additional reflected input per crop and an extra grouping pass. The previous EdgeFace-only pipeline at `d7d8b41` recovered 5,040 pairs, with no wrong pairs, in 28.75 seconds including clustering. The combined method missed 28 pairs on this sample. A separate constructed regression in `tests/test_p17_regroup.py` exercises 27 weak EdgeFace observations for which only the SFace neighbors can establish a group.

The benchmark reuses images across pairs and has now been used to check multiple implementations. The source filters generated identities with a recognition model. These numbers cannot establish performance on private footage, crowded scenes, severe occlusion or any other product.

To reproduce, save the `image` bytes served by the Hugging Face dataset viewer for test rows 0 through 399, default configuration, as `{identity}_{var}.jpg` in a disposable folder. The benchmark checks a combined digest of the filenames and bytes. It stops if the sample changes. The repository includes no portraits from this dataset.

```powershell
.local/people/Scripts/python.exe -m tools.check_face_benchmark .local/fixtures/synthetic-test
.local/people/Scripts/python.exe -m tools.check_face_benchmark .local/fixtures/synthetic-test --lighting
```

### Lighting and head position

The second command aligns the same generated portraits before reducing them to 20–44 pixels, applying side shadows and varying the color balance. This isolates the comparison stage. Detection found one face in 399 of 400 originals in this separate path. The check estimates head position using the horizontal nose displacement from the midpoint of the eyes. It counts pairs on opposite sides of a threshold of 0.18 eye spacings. This is an approximation, and the generated set has no measured camera angles.

The single-view run treats each measured face as its own track. The three-view run uses the supplied synthetic labels to build 128 short tracks of similar poses, then shuffles those tracks. Only descriptors and simulated intervals reach the grouping algorithm. The table shows true matches on this reused sample. No cross-person pairs were observed in these baseline or final runs.

| Correctly grouped pairs | Baseline at 30db9ac | Selective balancing and pose checks | Group priority at 65c1aaa | With isolated views |
| --- | ---: | ---: | ---: | ---: |
| Single views | 3,534 / 5,153 | 3,975 / 5,153 | 4,034 / 5,153 | 4,325 / 5,153 |
| Single views across head positions | 1,456 / 2,129 | 1,626 / 2,129 | 1,643 / 2,129 | 1,748 / 2,129 |
| Three-view tracks | 291 / 488 | 353 / 488 | 353 / 488 | 353 / 488 |
| Three-view tracks across head positions | 104 / 178 | 134 / 178 | 134 / 178 | 134 / 178 |

The final three-view check could use 109 of the 128 tracks. These runs reuse generated labels and vary the images after detection. They do not test finding faces in dark video, real occlusions, or identity accuracy on an independent labeled recording.

### Speaker models on Windows

After [people setup](ui.md#optional-model-setup-on-windows), install the 26.5 MB WeSpeaker ResNet34-LM ONNX encoder with `uv run python -m tools.track_models wespeaker`. In `VOICE_GROUPING=auto` the worker prefers the verified pyannote 3.1 environment below. Without that environment, automatic mode uses both installed ONNX encoders when possible. Pyannote 3.0 and ERes2Net form the initial turns, preserving short and overlapping speech as unassigned. WeSpeaker checks the clean turns independently. ERes2Net provides a second comparison for grouping. If only one local encoder is installed, the worker uses it alone. Set `VOICE_GROUPING=wespeaker` or `VOICE_GROUPING=eres2net` to choose a single local encoder. Restart the API and worker after changing models.

After the initial speaker matches, the two encoders can recover a split when they both favor the same candidates. Each group must have at least one neighbor with scores of 0.55 or more in WeSpeaker and 0.50 or more in ERes2Net. Every pair in the proposed set must reach 0.50 and 0.40 respectively, with a margin of 0.12 over any outside competitor in each model. All groups must select exactly the same set including themselves. Three or more groups require an established group. Direct member checks, incomplete measurements, overlapping intervals and manual edits can veto a merge. These thresholds operate on normalized vectors and do not represent calibrated probabilities. No speaker count is supplied. One pass examines up to 4,096 candidate groups, with up to 16 neighbors per group.

The `--wespeaker` check also runs both ONNX diarization configurations on 16 generated phrases before scoring the final groups. The check uses known turn boundaries only when evaluating the center of each phrase. WeSpeaker produced four initial tracks and the hybrid path produced five. Both returned two groups and classified all 16 phrase centers correctly. The separate comparison with known intervals recovered all 56 same-speaker pairs with zero cross-speaker pairs. These checks leave boundary accuracy and real-world diarization error unmeasured.

For the optional main-branch diarizer, first get access to [speaker diarization 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0). Supply a read token in the shell's `HF_TOKEN` during installation only. Keep it out of the repository. Run from the repository root in PowerShell.

```powershell
uv venv --python 3.12 .local/pyannote
uv pip install --python .local/pyannote/Scripts/python.exe "pyannote.audio==3.4.0" "huggingface-hub<1" "torch==2.6.0" "torchaudio==2.6.0"
.local/pyannote/Scripts/python.exe -m tools.main_voices install
```

The install command checks that both models load offline before marking the environment ready. This path uses the diarizer's speaker labels within each bounded window and checks WeSpeaker embeddings on clean turns of at least 800 ms using up to 30 seconds of audio. Overlaps need review. The local ONNX comparison pass links eligible groups across windows. The gated runtime still needs validation on approved footage. The synthetic voice checks cover the ONNX paths only.
