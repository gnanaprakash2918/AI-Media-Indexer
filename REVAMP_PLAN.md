# AI-Media-Indexer: Complete Revamp Plan

**Goal:** Rebuild `AI-Media-Indexer` from a clean slate (`new-revamp`) into a **fast, hardware-agnostic, high-accuracy, massive-scale video indexing, search, editing, and RAG platform**—combining every feature built across all prior branches while stripping away SSO/multi-tenancy overhead, Ollama bottlenecks, and redundant model bloat.

---

## 1. Diagnosis: Why a Complete Revamp (Lessons from `plan.md` & Prior Branches)

| Source | What Was Strong | What Held It Back (Why We Replace/Simplify It) |
| --- | --- | --- |
| **`plan.md`** | Progressive chunked indexing, normalized `[start_ms, end_ms)` PTS clock, PostgreSQL authoritative timeline + Qdrant candidate index, outbox consistency, CoMET/QVHighlights evaluation rigor | Over-weighted toward multi-tenant enterprise compliance (OIDC/SAML/SCIM/PostgreSQL RLS/tenant-scoped keys) and throttled around an 8 GB laptop constraint; specified 4+ separate encoders (`SigLIP` + `BGE-M3` + `CLAP` + `BGE-reranker`). |
| **`origin/revamp`** | Clean monorepo (`apps/api`, `apps/worker`, `apps/web`, `packages/core`, `eval/`), HAVEN agent loop (`haven_loop.py`), stage-major scheduler, CCTV profile, `eval/run.py`, modern web components | Still coupled to tenant/API-key auth middleware (`packages/core/auth/tenant.py`), separate encoder microservice running `SigLIP` + `BGE-M3` + `CLAP` concurrently, and omitted features from earlier branches (manipulation/redaction, social graph, Indic/Tamil ASR routing, MCP/A2A, clip editor). |
| **`origin/arch-revamp` & `arch-revamp-experiment`** | Lazy loading, `uv` migration, Podman/containerization ideas, vLLM proposal in `REFACTOR_PLAN.md`, GraphRAG/temporal logic roadmap | Monolithic god classes (`VectorDB`, `SearchAgent`, `IngestionPipeline`), 10 Qdrant collections, Neo4j + Redis/Celery + SQLite sprawl, eager `torch` imports, `Ollama` sequential bottleneck. |
| **`origin/orchestrate`, `query-decompose`, `ingestion-pipeline-cleanup`** | Rich feature set: Indic/Tamil ASR, PII redaction & video inpainting/blur editor, content moderation, emotion, cinematography, active speaker, depth/speed estimation, perceptual fingerprinting, celebrity/TMDB enrichment, NER, social graph, MCP & A2A servers | Multi-model "councils" (`asr_council`, `vlm_council`) multiplied latency and VRAM by 3–5×; MUI-heavy frontend; Neo4j/pickle BM25 scalability bottlenecks; duplicate schemas & orchestrators. |

---

## 2. Analysis of HAVEN & `basic-video-rag-with-embeddinggemma2` (`vrag/rag.py`)

### What We Adopt Directly from `vrag/rag.py` + EmbeddingGemma 2
1. **Single Unified Multimodal Embedding Space (`google/embeddinggemma-2`, full `768-d` for highest accuracy):**
   - Replaces **4 separate models** (`SigLIP` 1152d + `BGE-M3` 1024d + `CLAP` 512d + `InternVideo` 1024d) with **one** selectively loadable backbone mapping text, keyframes, 1 fps video clips, 16 kHz audio, and fused inputs (`transcript + <|video|> + <|audio|>`) into one shared **full `768-d`** space.
   - **Maximum Accuracy Default (`768-d`):** Store and search **full `768-d` (`bf16`/`fp32`) vectors** in Qdrant by default so zero retrieval precision is lost. *(Optional MRL truncation to `512-d`/`256-d` with L2 re-normalization remains available in `eval/` benchmarks and configurable per profile if extreme RAM constraints require it later.)*
   - **Numerical Safety Rule:** Always run EmbeddingGemma 2 in **`bf16` or `fp32`** (never `fp16`, which causes silent degradation/NaNs) and **L2 re-normalize** outputs.
2. **Clean Swappable vLLM + Gemma 4 RAG Synthesis (`vrag/rag.py` pattern):**
   - OpenAI-compatible async client talking to **vLLM** running **Gemma 4** by default (`VLLM_BASE_URL`, `VLLM_MODEL`, optional `VLLM_API_KEY`—instantly swappable to any remote/local OpenAI-compatible endpoint via `.env` or Settings UI) with low temperature (`0.1`), passing retrieved timestamped transcripts + keyframes to synthesize grounded, cited answers.

### Where `vrag/rag.py` Stops Short — and How HAVEN + Our Pipeline Fix It
| Gap in Basic `vrag/rag.py` | Production Upgrade in This Revamp |
| --- | --- |
| Fixed ~30s transcript-led physical chunks (breaks on silent video, CCTV, fast cuts) | **Signal-driven Event Segmentation** (TransNet V2 shot cuts + Silero VAD + frame cosine delta → 2–60s canonical events + idle/sentinel windows). |
| In-memory numpy cosine matrix (breaks past a few hours) | **Qdrant** single unified collection (`events` + `hierarchy` points) with named **full `768-d`** multi-views (`fused`, `text`, `visual`, `audio`) + **PostgreSQL** authoritative timeline. |
| Dense-only similarity misses exact quotes, Tamil/proper nouns, OCR codes, counts | **Hybrid Retrieval:** EmbeddingGemma 2 multi-view Qdrant search **+** PostgreSQL `tsvector` FTS & `pg_trgm` exact/OCR/fuzzy search **+** SQL interval/count/first/last solver. |
| Flat single-hop top-k RAG struggles on multi-hour narratives | **HAVEN 4-Tier Hierarchy** (`Global Summary → Scenes → Entities E_g/E_e → Events/Clips`) + **Bounded Think-Act-Observe Agent** (Invariant A: visual fallback after caption misses; Invariant B: narrow >50s spans via captions before frame inspection; Invariant C: mandatory VLM visual confirmation on visual questions; Invariant D: strict step/frame budget). |

---

## 3. Lean, High-Speed Architecture (Hardware-Agnostic & Massively Scalable)

No SSO, no multi-tenant RLS, **zero auth**, no Neo4j, no Ollama, no Celery+Redis broker sprawl. Pure, fast, reproducible end-to-end video intelligence.

```mermaid
flowchart LR
    UI["Modern Web UI\n(React + Vite + Native Web APIs)"] --> API["FastAPI Server\n(Zero Auth: Search, Media Range/HLS, SSE, MCP/A2A)"]
    API --> PG[("PostgreSQL 16+\nTimelines, FTS/Trigram,\nEntity Graph, Job Queue")]
    API --> Q[("Qdrant\nUnified EmbeddingGemma 2\nFull 768-d Named Views")]
    API --> Store[("Object Store\nLocal FS or S3/MinIO")]
    API <--> vLLM["vLLM / Swappable Endpoint\n(Gemma 4 Default, OpenAI API\nContinuous Batching + Prefix Cache)"]
    Worker["Decoupled Worker Pool\n(SKIP LOCKED + Leases)"] --> PG
    Worker --> Q
    Worker --> Store
    Worker <--> vLLM
    Worker <--> Embed["Batched Inference Runner\n(EmbeddingGemma 2 bf16,\nFaster-Whisper + Diarizer,\nFast ONNX Tracking/OCR)"]
```

### Core Stack Decisions (Why It Is 5–10× Faster & Easy to Reproduce)
1. **vLLM + Gemma 4 Default (Swappable via URL, No Ollama):** Single OpenAI-compatible serving layer (`VLLM_BASE_URL` + `VLLM_MODEL`) defaulting to **Gemma 4** on vLLM, and instantly swappable to any local/remote OpenAI-compatible URL (another vLLM cluster, cloud endpoint, etc.) in `.env` or Settings UI. Enables **PagedAttention, continuous batching (`max_num_seqs`), FP8/BF16, and prefix caching** for 3–10× faster captioning, query planning, and HAVEN reasoning.
2. **Consolidated Model Matrix (Drop Redundant Models, Keep Maximum Accuracy):**

| Capability | Old Multi-Branch Bloat | Revamped Lean Selection | Speed / Accuracy Gain |
| --- | --- | --- | --- |
| **Multimodal Embeddings** | SigLIP + BGE-M3 + CLAP + InternVideo (4 models!) | **EmbeddingGemma 2 (`google/embeddinggemma-2`, `bf16`, full `768-d`)** | 1 unified vector space; 4× less VRAM; **full `768-d`** gives maximum cross-modal accuracy. |
| **VLM Captioning, Cinematography, Moderation, NER, Verification** | Separate VLM Council + NER + Cinematography + Content Moderation + Deep Research | **Gemma 4 via swappable vLLM URL** emitting **one structured JSON schema** per batched event | 1 batched vLLM call replaces 5 separate passes/models; deduplicated events (`cos > 0.96`) skip redundant VLM calls. |
| **ASR & Multilingual** | ASR Council (Whisper + SeamlessM4T + IndicConformer voting) + ROVER | **`faster-whisper` (`large-v3-turbo`, int8/fp16)** + Silero VAD; route **only** detected Indic/Tamil spans to lightweight `IndicConformer` (HF); optional LLM transcript cleanup using visual context | 4× faster than Whisper large-v3 + eliminates 3-model council overhead while keeping Tamil/code-switching accuracy. |
| **Lexical & Fuzzy Search** | Pickle BM25 file + BGE-M3 sparse postings | **PostgreSQL `tsvector` + GIN + `pg_trgm`** | Zero extra RAM/pickle startup; scales to millions of segments natively in SQL. |
| **Shot Cuts & OCR** | PySceneDetect + TransNet + PaddlePaddle + EasyOCR + Surya | **TransNet V2 (ONNX)** + **RapidOCR / PaddleOCR-ONNX** (only on text-detected/changed boxes + CCTV clock ROI) | Sub-millisecond ONNX inference; skips empty frames. |
| **Named Entity Tracking, Faces & Diarization** | InsightFace + DeepFace + FER + YOLO + SAM3 + RAFT + DepthAnything (uncoordinated) | **Unified Tracking & Diarization Core**: `PyAnnote` diarization + Active Speaker linking + `YOLO/RF-DETR` + `ByteTrack` + `InsightFace` (ONNX) → **persistent person/object tracks with live name labels & bounding boxes**; optional `Depth/Speed/Emotion/SAM` on-demand | Tracks named people/entities across every frame (`red`/color-coded boxes) and attributes every spoken line to its speaker cleanly. |
| **Cross-Encoder Rerank** | Heavy separate reranker on 100s | **Fast score fusion** (Qdrant multi-view + SQL FTS + temporal fit) → optional **lightweight reranker or vLLM VLM-verify** on top 5–10 only | Sub-second Stage-1 results; verification only where needed. |
| **Storage & Queue** | PostgreSQL + Qdrant + Neo4j + Redis + Celery + MinIO | **PostgreSQL 16+** (timeline + FTS + entity/social graph + `FOR UPDATE SKIP LOCKED` job queue) + **Qdrant** + **Local FS / S3** | 3 core services (`postgres`, `qdrant`, `vllm` + app) instead of 7+. |

---

## 4. Complete Feature Parity Matrix (Zero Features Left Behind)

Every capability from `main`, `arch-revamp`, `arch-revamp-experiment`, `ingestion-pipeline-cleanup`, `orchestrate`, `query-decompose`, `sprint-2-docker-transcribe`, and `revamp` is preserved and cleanly placed:

| Feature Area (All Branches) | Where It Lives in the Revamp |
| --- | --- |
| **Upload, Folder Scanner, Native Picker, Content ID / Dedupe** | Resumable chunked upload + local directory watcher/scanner + perceptual pHash deduplication (`videos.content_hash`, `perceptual_hash`) + automatic content classification (general, lecture, movie, sport, CCTV). |
| **Clock Normalization, Proxy, Thumbnails, Sprites** | Single-pass FFmpeg/PyAV (`NVDEC`/CPU): normalized `[start_ms, end_ms)` PTS mapping, chunked fMP4 proxy for instant seek, 16 kHz mono PCM, WebP keyframes, VTT scrub sprite sheets, audio waveforms. |
| **Speech, Subtitles, Tamil/Indic, Lyrics, Emotion** | Silero VAD → `faster-whisper` word-timed transcripts + `.srt`/`.vtt` import/export + Tamil/Indic router (`IndicConformer`) + lyric/music segmentation + speech emotion & audio level tags + contextual LLM transcript correction. |
| **Visual Signals, Events, OCR, Clock Reader** | TransNet V2 shots + frame motion/cosine dedupe + adaptive sentinel sampling + EmbeddingGemma 2 (`visual`, `video`, `audio`, `fused`) + selective RapidOCR + burned-in/CCTV clock OCR (`clock_reader`). |
| **VLM Captions, Cinematography, Moderation, NER** | Single batched vLLM structured-JSON pass per event: rich action/object caption, shot type/cinematography/aesthetics, content moderation flags, named entities, and uncertainty markers. |
| **Faces, Voices, Named Entity Tracking, Active Speaker & Enrichment** | First-class Face/Person detection, `ByteTrack` continuous bounding-box tracking, and clustering; Voice diarization (`PyAnnote`) + speaker clustering; Active Speaker audio-visual linking; **naming any person/entity immediately highlights them with a crisp red (or custom-color) bounding box + name tag across the video** and updates all diarized transcript turns; facial emotion + optional TMDB/OMDB/Web celebrity lookup. |
| **Entity Graph, Social Co-Occurrence & HAVEN Hierarchy** | PostgreSQL-backed Entity & Social Co-occurrence Graph (replaces Neo4j) + HAVEN 4-tier hierarchy: Global Summary → Scenes → Entities (`E_g`/`E_e`) → Events, plus cross-video entity appearances & setup/payoff links. |
| **Search: Hybrid, Temporal, Counts, Rerank, Snap, Verify** | Rule router (exact quotes, counts, first/last, durations in SQL) + optional vLLM query parser/decomposer + parallel Qdrant (`fused`/`text`/`visual`/`audio`) & Postgres (`tsvector`/`pg_trgm`) + temporal interval join (`BEFORE`/`AFTER`/`WITHIN`) + boundary snapper + SSE progressive streaming + VLM visual verifier. |
| **Video RAG (`vrag`) & HAVEN Agent + MCP & A2A** | Fast `vrag` multimodal Q&A mode (single-turn cited answer via vLLM) **+** Deep HAVEN Think-Act-Observe investigation mode (multi-step hierarchical browse & frame inspect) **+** **MCP server** (stdio/HTTP) **+** **A2A server** (`agent.json` card, async task & citation artifacts) **+** CLI (`ingest`, `search`, `agent`). |
| **Review, HITL Feedback, Clip Editor, PII Redaction & Export** | Reviewer tools (correct/wrong, adjust `[start_ms, end_ms)`, merge/split events, edit transcripts/identities, saved searches, deep links) **+** Video Editor & Manipulation pipeline (crop/trim, Gaussian blur/pixelate/inpaint PII faces/plates/regions, watermark, async FFmpeg export with frame-exact re-encode or fast copy). |
| **CCTV Profile & Analytics** | Opt-in CCTV library profile: wall-clock mapping with uncertainty, 5 fps motion-gated person/vehicle tracks, line-crossing, loitering, left-object rules, license-plate OCR, optional depth/speed estimation, automated retention pruning. |
| **Hardware-Agnostic Model & Pipeline Profiles** | Clean YAML/UI presets (`fast-cpu`, `balanced-gpu`, `max-accuracy`, `cctv`) + pluggable endpoints (`vllm` local/remote, Gemini/OpenAI-compatible API). No hardcoded 8 GB laptop assumptions—automatically scales batch sizes and concurrency to detected GPUs or remote vLLM clusters. |

---

## 5. Fast, Clean UI Architecture (Following `modern-web-guidance` Skill)

The UI will be a **lean React 19 + TypeScript + Vite** app with **zero heavy component libraries** (no MUI/Emotion runtime CSS-in-JS overhead) and strict adherence to `.agents/skills/modern-web-guidance/SKILL.md`:

- **Mandatory Skill Gate Before Coding Any UI Component:** Every view/primitive will first run `npx -y modern-web-guidance@latest search` + `retrieve` and apply the retrieved guides (e.g., light-dismiss `<dialog>`, native `popover`, accessible tabs, responsive sortable tables, `light-dark()` theming, CSS View Transitions, `content-visibility: auto`, lazy-loaded `<video>` range streaming, scroll-linked timeline indicators, accessible error announcements, IME-safe search submit).
- **Speed Targets (60 fps & Instant Perceived Latency):**
  - Virtualized search results and event timelines (`content-visibility: auto` + windowing for 10,000+ events).
  - Instant search-as-you-type / SSE progressive patching (Stage 1 lexical/dense hits appear in <300ms; reranked/verified updates patch smoothly without layout shift, `CLS = 0`).
  - Range-request HTTP video player with VTT sprite preview on scrub hover, normalized `[x1, y1, x2, y2]` SVG/Canvas overlay boxes (faces, objects, OCR, redaction masks), synchronized clickable word-level transcript, and `J`/`K`/`L`/frame-step shortcuts.
- **Unified Clean Navigation (8 Focused Views):**
  1. **Search & Timeline** (omnibox, modality/time/entity/tag filters, saved searches, progressive results, debug retrieval/score breakdown toggle)
  2. **Player & Review** (frame-exact player, event heatmap, **clean speaker-diarized transcript** with color-coded speaker pills & auto-scroll, **real-time red/color-coded bounding-box overlays + name tags for tracked people/entities** that update live when you name or filter an entity, OCR boxes, HITL boundary/transcript correction)
  3. **Ask / Video RAG & HAVEN** (toggle between Fast `vrag` Q&A and Deep HAVEN Investigation with live Think-Act-Observe step trace & clickable timestamp citations)
  4. **Ingest & Pipeline** (drag-and-drop upload, local folder scan, per-stage live SSE progress bars, pause/resume/retry, hardware throughput telemetry)
  5. **Library & Graph** (videos, chapters/scenes, entity & social co-occurrence graph explorer, cross-video appearances)
  6. **Entities, Faces & Voices** (name any detected person/face or voice cluster, merge/split clusters, inspect active-speaker links, jump directly to every tracked red-box appearance across all videos)
  7. **Clip Editor & Redaction** (timeline trim, PII face/OCR auto-blur, manual brush/box redaction masks, watermark, export queue)
  8. **Settings & Benchmarks** (profile presets, vLLM/model endpoint config, feature toggles, live health + evaluation runner view)

---

## 6. Phased Implementation Plan & Exit Gates

Each phase delivers a **working vertical slice**, tests, and benchmark measurements before moving on.

### Phase 0: Clean Foundation, Contracts & Benchmark Harness
- **Deliverables:**
  - Clean `pyproject.toml` (`uv` workspace: `packages/core`, `apps/api`, `apps/worker`, `apps/web`, `eval/`), `.env.example`, `docker-compose.yaml` (`postgres`, `qdrant`, `vllm`), and hardware-agnostic `profiles/*.yaml` (`fast-cpu`, `balanced-gpu`, `max-accuracy`, `cctv`).
  - Unified `packages/core` domain schemas, `ModelManifest` versioning (embedding dim, MRL truncation, dtype `bf16`, VLM/ASR versions), and `ObjectStore` abstraction (Local FS / S3).
  - Golden synthetic + legal real test media fixtures (burned-in timecode VFR video, silent video, audio-only, multi-speaker, Tamil/English code-switching, OCR text, negative/empty queries) + `eval/` benchmark suite (Recall@1/5/10, mAP, Temporal IoU, All-Occurrence F1, Count accuracy, Index Real-Time Factor, Search p50/p95, RAM/VRAM peak).
- **Exit Gate:** `docker compose up` + `pytest` + benchmark CLI runs cleanly on a fresh machine; baseline hardware throughput recorded.

### Phase 1: Fast Media Clock, Proxy & Durable Job Engine
- **Deliverables:**
  - PostgreSQL schema (Alembic migrations): `videos`, `media_assets`, `chunks`, `stage_runs` (`FOR UPDATE SKIP LOCKED`, leases, heartbeats, reaper, retries, cancellation), `outbox`, `model_runs`.
  - Single-pass FFmpeg/PyAV pipeline (`NVDEC`/CPU auto-detect): VFR-safe PTS normalization (`[start_ms, end_ms)`), chunked fMP4 proxy, 16 kHz PCM audio, WebP keyframes, VTT sprite sheets, perceptual pHash deduplication, content classifier.
  - Upload API (resumable + local folder scanner) + Range-request media streaming API.
- **Exit Gate:** Long VFR fixture seeks within 1 frame of burned-in timecode; worker-kill chaos test at every stage boundary resumes with zero duplicate artifacts.

### Phase 2: Two-Speed Core Indexing (EmbeddingGemma 2 + Faster-Whisper + TransNet)
- **Deliverables:**
  - **Batched Inference Runner:** `EmbeddingGemma 2` (`bf16`, **full `768-d`**, L2-normalized) for text, keyframes, 1 fps video clips, 16 kHz audio, and fused multi-views; `faster-whisper` (`large-v3-turbo`) + Silero VAD + selective `IndicConformer` Tamil/Indic routing.
  - **Event Segmentation:** TransNet V2 (ONNX) shot boundaries + VAD + visual delta → canonical 2–60s events + sentinel windows for silent/static spans.
  - **Immediate Progressive Publish:** Per-chunk atomic commit to PostgreSQL (`tsvector`/`pg_trgm` + events/words) and Qdrant (`events` collection with full `768-d` named multi-views).
- **Exit Gate:** A 1-hour+ video becomes speech/visual/audio-searchable chunk-by-chunk in minutes; silent, audio-only, and Tamil speech fixtures return accurate timestamp hits; full `768-d` retrieval benchmark baseline recorded (with optional MRL comparison).

### Phase 3: vLLM Structured Understanding & Selective Perception
- **Deliverables:**
  - **vLLM Batched VLM Pipeline:** Deduplicates near-identical neighbor events (`cos > 0.96`), batches 1–4 keyframes + local transcript into one structured JSON call emitting caption, actions, objects, cinematography/shot-type, moderation flags, and NER entities.
  - **Continuous Entity Tracking & Diarization:** `YOLO/RF-DETR` + `ByteTrack` + `InsightFace` (ONNX) for dense frame-level bounding-box tracks, `PyAnnote` voice diarization + `ActiveSpeaker` audio-visual speaker attribution, RapidOCR on changed text boxes + burned-in clock reader, plus optional facial/speech emotion. Naming an entity binds their track & speaker turns to a named profile with red/custom-color bounding-box metadata.
  - **Contextual Subtitle Refinement:** Optional vLLM pass aligning noisy ASR words against OCR/visual context + `.srt`/`.vtt` export.
- **Exit Gate:** Held-out detail/OCR/entity recall improves significantly over Phase 2 baseline; failed optional detector degrades gracefully without blocking search.

### Phase 4: HAVEN Hierarchy, Social Graph & CCTV Profile
- **Deliverables:**
  - **PostgreSQL Entity & Social Graph:** Cross-chunk/cross-video entity resolution, co-occurrence edges, appearances, and optional TMDB/OMDB/Web celebrity enrichment.
  - **HAVEN 4-Tier Hierarchy:** Windowed scene grouping, chapter generation, global video summary, and setup/payoff event links (`EventLink`) stored in PostgreSQL + indexed in Qdrant (`hierarchy` views).
  - **CCTV Analytics Profile:** Wall-clock time mapping, 5 fps motion-gated person/vehicle tracks, line crossing, loitering, left-object rules, license-plate OCR, optional depth/speed estimation, retention policy job.
- **Exit Gate:** Entity co-occurrence graph queries, cross-scene narrative queries, and CCTV wall-clock + rule-alert fixtures pass integration tests.

### Phase 5: High-Precision Hybrid Retrieval, `vrag` & HAVEN Agent + MCP/A2A
- **Deliverables:**
  - **Fast Hybrid Search Engine:** Rule router (quotes, counts, first/last, durations via SQL) + cached vLLM query decomposer + concurrent Qdrant multi-view (`fused`, `text`, `visual`, `audio`) & Postgres (`tsvector`, `pg_trgm`, entity graph) retrieval + temporal interval join (`BEFORE`/`AFTER`/`WITHIN`) + boundary snapper + optional VLM top-k visual verification + SSE progressive patching.
  - **Dual Q&A Modes:**
    1. **Fast `vrag` Mode** (single-hop EmbeddingGemma 2 retrieval + vLLM multimodal synthesis with citations).
    2. **Deep HAVEN Agent Mode** (Think-Act-Observe loop over Global → Scene → Entity → Event → Frame Inspect with all 4 HAVEN policy invariants).
  - **Interfaces:** CLI (`ingest`, `search`, `agent`), **MCP Server** (stdio & HTTP), and **A2A Server** (`agent.json`, async task artifacts).
- **Exit Gate:** CoMET-style all-occurrence, count, temporal ordering, negative ("not found" vs "not indexed"), and multi-hop LVBench-style QA benchmarks pass target accuracy & latency gates; MCP/A2A protocol tests pass.

### Phase 6: Ultra-Fast Modern Web UI, Review & Video Manipulation/Editor
- **Deliverables:**
  - Run `modern-web-guidance` search/retrieve for every UI pattern before implementation.
  - Build lean React + TypeScript + Vite SPA covering all 8 views: Search & Review, Frame-Exact Player (with VTT sprites, synchronized transcript, normalized bbox overlays, keyboard shortcuts), `vrag` / HAVEN Chat, Ingest & Live Stage Monitor, Library & Social Graph Explorer, Faces & Voices Cluster Manager, **Video Editor & PII Redaction/Export** (blur/pixelate/inpaint masks, trim, watermark, async FFmpeg export), and Settings/Benchmarks.
- **Exit Gate:** Playwright E2E suite passes across all 8 views; Lighthouse performance/accessibility >= 95, `CLS = 0`, 10k-event timeline scrolls at 60 fps, reviewer completes find → inspect → edit/redact → export cleanly.

### Phase 7: Full Benchmarking, Chaos Testing & Reproducible Packaging
- **Deliverables:**
  - End-to-end scale benchmark (10 → 100+ hours simulated/real library), memory/VRAM profiling, Qdrant MRL + quantization Pareto report, chaos tests (worker kill, vLLM restart, corrupt media), CI pipeline (ruff, mypy, pytest, Playwright, container build), and one-command quickstart (`docker compose up` + `uv run`).
- **Exit Gate:** All automated unit, integration, E2E, chaos, and accuracy gates green; reproducible setup verified from a clean clone.

---

## 7. Locked Architectural Decisions

1. **Default VLM / Multimodal Model (Swappable):** **Gemma 4** served via **vLLM** OpenAI-compatible API, easily replaceable by updating `VLLM_BASE_URL` / `VLLM_MODEL` (and optional `VLLM_API_KEY`) in `.env` or the Settings UI.
2. **Embedding Dimension:** **Full `768-d` EmbeddingGemma 2 (`bf16`)** by default for maximum accuracy across text, visual, audio, and fused views.
3. **Named Entity Tracking & Diarization UX:** Continuous person/face tracking (`ByteTrack` + `InsightFace` + `PyAnnote` + active-speaker linking) rendered with **crisp red (or entity-colored) bounding boxes + name labels** on the video player and a **clean speaker-diarized transcript** whenever entities are named or queried.
4. **Security & Auth:** **Zero auth**—no SSO, no multi-tenancy, no RLS, no API keys across API, UI, MCP, or A2A.
