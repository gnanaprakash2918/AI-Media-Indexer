from __future__ import annotations

import asyncio
import shutil
import socket
import subprocess
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import select

from apps.worker.adapters import (
    AudioEventsAdapter,
    FasterWhisperASRAdapter,
    PaddleOCRDetAdapter,
    PyannoteDiarizerAdapter,
    SigLIPAdapter,
    TransNetAdapter,
)
from apps.worker.scheduler import StageHandler, StageMajorScheduler
from apps.worker.stages._common import (
    load_npy_bytes,
    maybe_enqueue_stage2,
    save_npy_bytes,
)
from apps.worker.stages.s0_proxy import run_stage0_proxy
from apps.worker.stages.s1a_visual import (
    VisualStageModels,
    compute_motion_energy,
    decode_chunk_1fps_keyframes,
    decode_chunk_48x27_frames,
    run_stage1a_visual,
)
from apps.worker.stages.s1b_audio import (
    AudioStageModels,
    is_audio_silent,
    run_stage1b_audio,
    slice_wav_16k,
)
from apps.worker.stages.s2_events import (
    compute_cosine_distances,
    detect_audio_tag_shifts,
    detect_motion_onset_cuts,
    detect_new_ocr_boxes,
    flag_visual_change_points,
    run_stage2_events,
    segment_events_from_signals,
)
from packages.core.db.models import (
    AudioTag,
    ChunkState,
    Event,
    Library,
    Shot,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    Word,
)
from packages.core.db.repos import ChunkSpec, enqueue_chunks
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.domain import NormBox
from packages.core.ports import (
    ASR,
    AudioEncoder,
    AudioTagger,
    Diarizer,
    FrameEncoder,
    OCRDetector,
    ShotDetector,
)
from packages.core.storage import LocalObjectStore


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)


def _resolve_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        from apps.worker.stages.s0_proxy import _resolve_binary

        return _resolve_binary("ffmpeg")
    except FileNotFoundError:
        return None


def _make_fake_siglip() -> SigLIPAdapter:
    class FakeProcessor:
        def __call__(self, *, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, Any]:
            del return_tensors
            # Produce a distinct deterministic vector per mean RGB color
            import torch

            rows = []
            for img in images:
                arr = np.asarray(img, dtype=np.float32).mean(axis=(0, 1)) / 255.0
                vec = np.zeros((1152,), dtype=np.float32)
                vec[:3] = arr + 0.01
                vec[3] = 0.5
                rows.append(vec)
            return {"pixel_values": torch.from_numpy(np.stack(rows, axis=0))}

    class FakeModel:
        def parameters(self) -> Any:
            import torch

            return iter([torch.zeros(1, dtype=torch.float32)])

        def get_image_features(self, *, pixel_values: Any) -> Any:
            return pixel_values

    return SigLIPAdapter(processor=FakeProcessor(), model=FakeModel(), device="cpu")


def _make_fake_transnet(cut_frames: set[int] | None = None) -> TransNetAdapter:
    import torch

    cuts = cut_frames or set()

    class FakeNet:
        def __call__(self, batch: Any) -> tuple[Any, dict[str, Any]]:
            # batch shape [1, 100, 27, 48, 3]; detect color jumps between consecutive frames
            f = batch[0].float().mean(dim=(1, 2, 3))
            diffs = torch.zeros((1, batch.shape[1], 1), dtype=torch.float32)
            diffs[0, 1:, 0] = torch.where(
                torch.abs(f[1:] - f[:-1]) > 30.0,
                torch.tensor(8.0),
                torch.tensor(-8.0),
            )
            for cf in cuts:
                if 0 <= cf < batch.shape[1]:
                    diffs[0, cf, 0] = 8.0
            return diffs, {"many_hot": diffs}

    return TransNetAdapter(model=FakeNet(), device="cpu")


def _make_fake_ocr(boxes_fn: Any = None) -> PaddleOCRDetAdapter:
    def _det(rgb: np.ndarray) -> Any:
        if boxes_fn is not None:
            return boxes_fn(rgb)
        # Emit a text box if bright pixels exist in center strip
        if float(rgb[10:20, 10:20].mean()) > 200.0:
            return [np.array([[10, 10], [60, 10], [60, 30], [10, 30]], dtype=np.float32)]
        return []

    return PaddleOCRDetAdapter(detector=_det)


def _make_fake_asr(segments: list[dict[str, Any]] | None = None) -> FasterWhisperASRAdapter:
    segs_data = segments or [
        {
            "start": 0.5,
            "end": 2.0,
            "text": "Hello world",
            "language": "en",
            "avg_logprob": -0.2,
            "words": [
                {"start": 0.5, "end": 1.1, "word": "Hello", "probability": 0.95},
                {"start": 1.2, "end": 2.0, "word": "world", "probability": 0.92},
            ],
        },
        {
            "start": 2.5,
            "end": 4.0,
            "text": "Vanakkam",
            "language": "ta",
            "avg_logprob": -0.3,
            "words": [
                {"start": 2.5, "end": 4.0, "word": "Vanakkam", "probability": 0.88},
            ],
        },
    ]

    class FakeWhisper:
        def transcribe(self, audio: Any, **_kwargs: Any) -> tuple[list[Any], Any]:
            del audio
            objs = []
            for s in segs_data:
                words = [SimpleNamespace(**w) for w in s.get("words", [])]
                objs.append(
                    SimpleNamespace(
                        start=s["start"],
                        end=s["end"],
                        text=s["text"],
                        language=s.get("language"),
                        avg_logprob=s.get("avg_logprob", -0.2),
                        words=words,
                    )
                )
            return objs, SimpleNamespace(language="en")

        def detect_language(self, seg_audio: np.ndarray) -> tuple[str, float, list[Any]]:
            del seg_audio
            return ("en", 0.99, [])

    return FasterWhisperASRAdapter(model=FakeWhisper(), device="cpu")


def _make_fake_diarizer(
    turns: list[tuple[float, float, str]] | None = None,
    centroids: dict[str, np.ndarray] | None = None,
) -> PyannoteDiarizerAdapter:
    t_list = turns or [(0.4, 2.2, "SPEAKER_00"), (2.4, 4.1, "SPEAKER_01")]
    c0 = np.zeros((256,), dtype=np.float32)
    c0[0] = 1.0
    c1 = np.zeros((256,), dtype=np.float32)
    c1[1] = 1.0
    c_map = centroids or {"SPEAKER_00": c0, "SPEAKER_01": c1}

    class FakeAnnotation:
        def itertracks(self, yield_label: bool = True) -> list[tuple[Any, str, str]]:
            del yield_label
            return [
                (SimpleNamespace(start=s, end=e), f"t_{i}", lbl)
                for i, (s, e, lbl) in enumerate(t_list)
            ]

        def labels(self) -> list[str]:
            return list(c_map.keys())

    def _pipe(_inp: Any, return_embeddings: bool = True) -> Any:
        del return_embeddings
        embs = np.stack([c_map[lbl] for lbl in c_map], axis=0)
        return FakeAnnotation(), embs

    return PyannoteDiarizerAdapter(pipeline=_pipe, device="cpu")


def _make_fake_audio_events() -> AudioEventsAdapter:
    import torch

    class FakeASTProc:
        def __call__(self, win: np.ndarray, sampling_rate: int, return_tensors: str = "pt") -> dict[str, Any]:
            del win, sampling_rate, return_tensors
            return {"input_values": torch.zeros((1, 10, 128), dtype=torch.float32)}

    class FakeASTModel:
        config = SimpleNamespace(id2label={0: "Speech", 1: "Music"})

        def parameters(self) -> Any:
            return iter([torch.zeros(1, dtype=torch.float32)])

        def __call__(self, **_kwargs: Any) -> Any:
            logits = torch.tensor([[2.0, -3.0]], dtype=torch.float32)
            return SimpleNamespace(logits=logits)

    class FakeClapProc:
        def __call__(self, audio: np.ndarray, sampling_rate: int, return_tensors: str = "pt") -> dict[str, Any]:
            del audio, sampling_rate, return_tensors
            return {"input_features": torch.zeros((1, 512), dtype=torch.float32)}

    class FakeClapModel:
        def parameters(self) -> Any:
            return iter([torch.zeros(1, dtype=torch.float32)])

        def get_audio_features(self, *, input_features: Any) -> Any:
            out = input_features.clone()
            out[:, 0] = 1.0
            return out

    return AudioEventsAdapter(
        ast_processor=FakeASTProc(),
        ast_model=FakeASTModel(),
        clap_processor=FakeClapProc(),
        clap_model=FakeClapModel(),
        device="cpu",
    )


def _write_wav(path: Path, duration_s: float, *, sample_rate: int = 16000, freq: float = 0.0) -> Path:
    n_samples = round(duration_s * sample_rate)
    if freq > 0.0:
        t = np.arange(n_samples, dtype=np.float32) / sample_rate
        samples = (0.3 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    else:
        samples = np.zeros((n_samples,), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


@pytest.mark.asyncio
async def test_visual_and_audio_adapters_protocols_and_outputs(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    siglip = _make_fake_siglip()
    assert isinstance(siglip, FrameEncoder)
    assert siglip.encode_images([]).shape == (0, 1152)

    img_a = np.full((32, 32, 3), 10, dtype=np.uint8)
    img_b = np.full((32, 32, 3), 240, dtype=np.uint8)
    vecs = siglip.encode_images([img_a, img_b])
    assert vecs.shape == (2, 1152)
    assert vecs.dtype == np.float16
    norms = np.linalg.norm(vecs.astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)

    transnet = _make_fake_transnet()
    assert isinstance(transnet, ShotDetector)
    frames = np.zeros((60, 27, 48, 3), dtype=np.uint8)
    frames[30:] = 250
    cuts = transnet.detect_cuts_ms(frames, fps=30.0)
    assert cuts == [1033]

    ocr = _make_fake_ocr()
    assert isinstance(ocr, OCRDetector)
    bright_frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    boxes = ocr.detect_boxes(bright_frame)
    assert len(boxes) == 1
    assert isinstance(boxes[0], NormBox)
    assert boxes[0].x1 == pytest.approx(0.1)
    assert boxes[0].y2 == pytest.approx(0.3)

    wav = _write_wav(tmp_path / "speech.wav", 4.5, freq=440.0)
    asr = _make_fake_asr()
    assert isinstance(asr, ASR)
    segs = await asr.transcribe(str(wav))
    assert len(segs) == 2
    assert segs[0]["language"] == "en"
    assert segs[1]["language"] == "ta"
    assert len(segs[0]["words"]) == 2

    diar = _make_fake_diarizer()
    assert isinstance(diar, Diarizer)
    turns = await diar.diarize(str(wav))
    assert len(turns) == 2
    assert len(turns[0]["centroid"]) == 256

    audio_ev = _make_fake_audio_events()
    assert isinstance(audio_ev, AudioTagger)
    assert isinstance(audio_ev, AudioEncoder)
    wav_bytes = wav.read_bytes()
    tags = await audio_ev.tag_audio(wav_bytes)
    assert any(t["label"] == "Speech" for t in tags)
    clap_vec = await audio_ev.encode_audio(wav_bytes)
    assert len(clap_vec) == 512
    assert np.linalg.norm(clap_vec) == pytest.approx(1.0, abs=1e-2)


def test_pyav_decode_1fps_keyframes_and_48x27_and_motion(tmp_path: Path) -> None:
    ffmpeg = _resolve_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg not available")

    raw_mp4 = tmp_path / "two_scenes.mp4"
    proxy_mp4 = tmp_path / "proxy.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x180:r=30:d=3",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(raw_mp4),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw_mp4),
            "-vf",
            "scale=-2:360,fps=30",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-force_key_frames",
            "expr:gte(t,n_forced*1)",
            str(proxy_mp4),
        ],
        check=True,
        capture_output=True,
    )

    ts_ms, keyframes = decode_chunk_1fps_keyframes(proxy_mp4, 0, 6000)
    assert len(ts_ms) == 6
    assert ts_ms == [0, 1000, 2000, 3000, 4000, 5000]
    energies = compute_motion_energy(keyframes)
    assert energies[0] == 0.0
    assert energies[1] < 0.01
    assert energies[3] > 0.2

    frames_48x27, fps, first_pts = decode_chunk_48x27_frames(proxy_mp4, 0, 6000)
    assert frames_48x27.shape[1:] == (27, 48, 3)
    assert frames_48x27.dtype == np.uint8
    assert fps == pytest.approx(30.0, abs=0.5)
    assert first_pts == 0


def test_wav_slice_and_silence_detection(tmp_path: Path) -> None:
    silent_wav = _write_wav(tmp_path / "silent.wav", 4.0, freq=0.0)
    pcm_silent, sr = slice_wav_16k(silent_wav, 1000, 3000)
    assert sr == 16000
    assert len(pcm_silent) == 32000
    assert is_audio_silent(pcm_silent)

    tone_wav = _write_wav(tmp_path / "tone.wav", 4.0, freq=440.0)
    pcm_tone, _ = slice_wav_16k(tone_wav, 1000, 3000)
    assert not is_audio_silent(pcm_tone)


def test_stage2_segmentation_rules_and_idle_detection() -> None:
    # Build 140s timeline:
    # [0, 30s): static blue (idle)
    # [30s, 31.2s): 1.2s transitional frame (< 2s -> should merge!)
    # [31.2s, 105s): static red > 60s (73.8s) with an internal visual spike at 68s -> split!
    # [105s, 140s): identical green split in half with no speech/text change -> merge >= 0.95!
    ts = [sec * 1000 for sec in range(140)]
    vecs = np.zeros((140, 16), dtype=np.float32)
    motion = [0.0] * 140
    ocr: list[list[dict[str, float]]] = [[] for _ in range(140)]

    for t in range(30):
        vecs[t, 0] = 1.0
    # 30s..31s short segment (more similar to [31s..68s) than [0..30s))
    vecs[30, 1] = 1.0
    vecs[30, 2] = 0.2
    motion[30] = 0.4
    # 31s..105s: red with internal change at 68s
    for t in range(31, 68):
        vecs[t, 2] = 1.0
        motion[t] = 0.2
    for t in range(68, 105):
        vecs[t, 3] = 1.0
        motion[t] = 0.2
    # 105s..140s: identical vector, silent, zero motion (idle)
    for t in range(105, 140):
        vecs[t, 4] = 1.0

    dists = compute_cosine_distances(vecs)
    assert dists[30] == pytest.approx(1.0, abs=1e-5)
    assert dists[68] == pytest.approx(1.0, abs=1e-5)

    vc_cuts = flag_visual_change_points(ts, dists)
    assert 30_000 in vc_cuts
    assert 68_000 in vc_cuts

    # Test boundary snap (shot at 29_600 snaps cut 30_000 within 1000ms),
    # <2s merge, >60s split, >=0.95 merge, and idle flagging
    events = segment_events_from_signals(
        duration_ms=140_000,
        timestamps_ms=ts,
        vectors=vecs,
        motion_energy=motion,
        ocr_boxes=ocr,
        shot_spans_ms=[(0, 29_600), (29_600, 105_000), (105_000, 140_000)],
        speaker_spans=[],
        transcript_spans=[],
        audio_tags=[(105_000, 125_000, "Music"), (125_000, 140_000, "Speech")],
    )
    assert events
    assert events[0]["start_ms"] == 0
    assert events[0]["end_ms"] == 29_600
    assert events[-1]["end_ms"] == 140_000
    # [0, 29_600) has zero motion, no speech, no new text -> is_idle=True
    assert events[0]["is_idle"] is True
    assert events[0]["keyframe_timestamps_ms"] == []
    # No event < 2s
    assert all((e["end_ms"] - e["start_ms"]) >= 2000 for e in events)
    # Active events have 1..4 keyframes
    active = [e for e in events if not e["is_idle"]]
    assert len(active) >= 2
    for ev in active:
        assert 1 <= len(ev["keyframe_timestamps_ms"]) <= 4


def test_stage2_helper_detectors_and_speech_text_guard() -> None:
    ts = [0, 1000, 2000, 3000, 4000]
    boxes = [
        [],
        [{"x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.2}],
        [{"x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.2}],
        [{"x1": 0.5, "y1": 0.5, "x2": 0.8, "y2": 0.7}],
        [{"x1": 0.5, "y1": 0.5, "x2": 0.8, "y2": 0.7}],
    ]
    ocr_cuts, new_flags = detect_new_ocr_boxes(ts, boxes)
    assert ocr_cuts == [1000, 3000]
    assert new_flags == [False, True, False, True, False]

    tag_cuts = detect_audio_tag_shifts(
        [(0, 2500, "Music"), (2500, 5000, "Speech"), (5000, 5500, "Dog")]
    )
    assert tag_cuts == [2500]

    motion_cuts = detect_motion_onset_cuts(ts, [0.0, 0.0, 0.2, 0.3, 0.0])
    assert motion_cuts == [2000]

    # Identical vectors across [0, 10s) and [10s, 20s) MUST NOT merge if transcript changes
    vecs = np.ones((20, 8), dtype=np.float32)
    evs = segment_events_from_signals(
        duration_ms=20_000,
        timestamps_ms=[i * 1000 for i in range(20)],
        vectors=vecs,
        motion_energy=[0.1] * 20,
        ocr_boxes=[[] for _ in range(20)],
        shot_spans_ms=[(0, 20_000)],
        speaker_spans=[(0, 10_000, "spk_0"), (10_000, 20_000, "spk_1")],
        transcript_spans=[(1000, 9000, "hello"), (11000, 19000, "goodbye")],
        audio_tags=[],
    )
    assert len(evs) == 2
    assert (evs[0]["start_ms"], evs[0]["end_ms"]) == (0, 10_000)
    assert (evs[1]["start_ms"], evs[1]["end_ms"]) == (10_000, 20_000)


def test_npy_roundtrip_utility() -> None:
    arr = np.random.default_rng(0).normal(size=(4, 1152)).astype(np.float16)
    restored = load_npy_bytes(save_npy_bytes(arr))
    assert restored.dtype == np.float16
    assert restored.shape == (4, 1152)
    assert np.array_equal(restored, arr)


@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Live Postgres not reachable on localhost:5432")
@pytest.mark.asyncio
async def test_phase2_live_postgres_end_to_end_and_cross_chunk_speakers(
    tmp_path: Path,
) -> None:
    ffmpeg = _resolve_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg not available")
    pytest.importorskip("torch")

    engine = create_engine()
    factory = create_session_factory(engine)
    store = LocalObjectStore(tmp_path / "store")
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    silent_vid_id = uuid.uuid4()

    # Create a 6-second 2-scene video with audio
    src_mp4 = tmp_path / "src.mp4"
    await asyncio.to_thread(
        subprocess.run,
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x180:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=6",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    # Create a 4-second silent static video (no audio stream)
    silent_mp4 = tmp_path / "silent_static.mp4"
    await asyncio.to_thread(
        subprocess.run,
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=30:d=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-an",
            str(silent_mp4),
        ],
        check=True,
        capture_output=True,
    )

    try:
        await store.put_file(f"videos/{vid_id}/source.mp4", src_mp4, content_type="video/mp4")
        await store.put_file(
            f"videos/{silent_vid_id}/source.mp4", silent_mp4, content_type="video/mp4"
        )

        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"p2-lib-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    source_uri=f"videos/{vid_id}/source.mp4",
                    content_hash=f"h1-{vid_id}",
                    duration_ms=0,
                    status="queued",
                )
            )
            session.add(
                Video(
                    id=silent_vid_id,
                    library_id=lib_id,
                    source_uri=f"videos/{silent_vid_id}/source.mp4",
                    content_hash=f"h2-{silent_vid_id}",
                    duration_ms=0,
                    status="queued",
                )
            )
            await session.flush()
            await enqueue_chunks(
                session, vid_id, [ChunkSpec(chunk_idx=0, stage="s0_proxy")]
            )
            await enqueue_chunks(
                session, silent_vid_id, [ChunkSpec(chunk_idx=0, stage="s0_proxy")]
            )

        # Run Stage 0 for both videos
        async with session_scope(factory) as session:
            await run_stage0_proxy(session, store, vid_id, chunk_ms=4000, overlap_ms=1000)
            await run_stage0_proxy(session, store, silent_vid_id, chunk_ms=4000, overlap_ms=1000)

        # Verify Stage 2 cannot be triggered early before s1a & s1b complete
        async with session_scope(factory) as session:
            assert not await maybe_enqueue_stage2(session, vid_id)
            with pytest.raises(RuntimeError):
                await run_stage2_events(session, store, vid_id)

        # Shared centroids across chunks to verify speaker linking
        c_shared = np.zeros((256,), dtype=np.float32)
        c_shared[0] = 1.0
        c_other = np.zeros((256,), dtype=np.float32)
        c_other[5] = 1.0

        vis_models = VisualStageModels(
            siglip=_make_fake_siglip(),
            transnet=_make_fake_transnet(),
            ocr_det=_make_fake_ocr(),
        )
        aud_models = AudioStageModels(
            asr=_make_fake_asr(
                segments=[
                    {
                        "start": 0.2,
                        "end": 1.8,
                        "text": "Test speech",
                        "language": "en",
                        "avg_logprob": -0.1,
                        "words": [
                            {"start": 0.2, "end": 0.9, "word": "Test", "probability": 0.99},
                            {"start": 1.0, "end": 1.8, "word": "speech", "probability": 0.97},
                        ],
                    }
                ]
            ),
            diarizer=_make_fake_diarizer(
                turns=[(0.2, 2.0, "LOCAL_SPK")],
                centroids={"LOCAL_SPK": c_shared},
            ),
            audio_events=_make_fake_audio_events(),
        )

        # Run s1b_audio, s1a_visual, s2_events via StageMajorScheduler
        handlers = {
            "s1b_audio": StageHandler(
                name="s1b_audio",
                load_model=lambda: aud_models,
                unload_model=lambda _m: None,
                process_batch=lambda s, chunks, m, ctx: _run_s1b_test_batch(s, chunks, m, ctx),
                batch_size=4,
            ),
            "s1a_visual": StageHandler(
                name="s1a_visual",
                load_model=lambda: vis_models,
                unload_model=lambda _m: None,
                process_batch=lambda s, chunks, m, ctx: _run_s1a_test_batch(s, chunks, m, ctx),
                batch_size=4,
            ),
            "s2_events": StageHandler(
                name="s2_events",
                process_batch=lambda s, chunks, _m, ctx: _run_s2_test_batch(s, chunks, ctx),
                batch_size=1,
            ),
        }

        scheduler = StageMajorScheduler(
            session_factory=factory,
            object_store=store,
            handlers=handlers,
            reclaim_stale_seconds=None,
        )
        stats = await scheduler.run_once()
        assert stats.processed["s1a_visual"] >= 2
        assert stats.processed["s1b_audio"] >= 1
        assert stats.processed["s2_events"] == 2

        async with session_scope(factory) as session:
            # Verify vid_id outputs
            shots = list(
                (await session.scalars(select(Shot).where(Shot.video_id == vid_id))).all()
            )
            assert len(shots) >= 2
            segs = list(
                (
                    await session.scalars(
                        select(TranscriptSegment).where(TranscriptSegment.video_id == vid_id)
                    )
                ).all()
            )
            assert len(segs) >= 1
            words = list(
                (await session.scalars(select(Word).where(Word.video_id == vid_id))).all()
            )
            assert len(words) >= 2
            voices = list(
                (await session.scalars(select(Voice).where(Voice.video_id == vid_id))).all()
            )
            # Both chunks had matching centroid c_shared -> linked into 1 Voice!
            assert len(voices) == 1
            assert voices[0].speaker_cluster_id == "spk_000"
            turns = list(
                (
                    await session.scalars(
                        select(SpeakerTurn).where(SpeakerTurn.video_id == vid_id)
                    )
                ).all()
            )
            assert all(t.speaker_cluster_id == "spk_000" for t in turns)
            atags = list(
                (await session.scalars(select(AudioTag).where(AudioTag.video_id == vid_id))).all()
            )
            assert len(atags) >= 1

            events = list(
                (
                    await session.scalars(
                        select(Event)
                        .where(Event.video_id == vid_id)
                        .order_by(Event.event_idx.asc())
                    )
                ).all()
            )
            assert len(events) >= 1
            active_evs = [e for e in events if not e.is_idle]
            assert len(active_evs) >= 1
            for ev in active_evs:
                assert 1 <= len(ev.keyframe_keys) <= 4
                for kf_key in ev.keyframe_keys:
                    data = await store.get_object(kf_key)
                    assert data[:4] == b"RIFF"  # WebP header

            # Verify silent_vid_id is marked has_audio=False and all events is_idle=True
            silent_video = await session.get(Video, silent_vid_id)
            assert silent_video is not None
            assert silent_video.modality_flags.get("has_audio") is False
            silent_events = list(
                (await session.scalars(select(Event).where(Event.video_id == silent_vid_id))).all()
            )
            assert len(silent_events) >= 1
            assert all(e.is_idle for e in silent_events)

            # Also verify a chunk with an empty wav track via run_stage1b_audio sets has_audio=False
            empty_wav = _write_wav(tmp_path / "empty_track.wav", 2.0, freq=0.0)
            await store.put_file(
                f"videos/{silent_vid_id}/audio.wav", empty_wav, content_type="audio/wav"
            )
            silent_video.wav_key = f"videos/{silent_vid_id}/audio.wav"
            silent_video.modality_flags = {"has_video": True, "has_audio": True}
            await session.flush()
            fake_chunk = ChunkState(
                id=uuid.uuid4(),
                video_id=silent_vid_id,
                chunk_idx=99,
                start_ms=0,
                end_ms=2000,
                stage="s1b_audio",
            )
            res_silent = await run_stage1b_audio(
                session, store, silent_vid_id, fake_chunk, models=aud_models
            )
            assert res_silent.has_audio is False
            await session.refresh(silent_video)
            assert silent_video.modality_flags["has_audio"] is False

            # Also verify distinct speaker centroid creates spk_001
            aud_other = AudioStageModels(
                asr=aud_models.asr,
                diarizer=_make_fake_diarizer(
                    turns=[(0.2, 1.5, "OTHER")],
                    centroids={"OTHER": c_other},
                ),
                audio_events=aud_models.audio_events,
            )
            c_other_chunk = ChunkState(
                id=uuid.uuid4(),
                video_id=vid_id,
                chunk_idx=50,
                start_ms=0,
                end_ms=2000,
                stage="s1b_audio",
            )
            await run_stage1b_audio(
                session, store, vid_id, c_other_chunk, models=aud_other, overlap_ms=0
            )
            voices_after = list(
                (await session.scalars(select(Voice).where(Voice.video_id == vid_id))).all()
            )
            assert {v.speaker_cluster_id for v in voices_after} == {"spk_000", "spk_001"}
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()


async def _run_s1a_test_batch(
    session: Any, chunks: list[ChunkState], models: VisualStageModels, ctx: Any
) -> list[uuid.UUID]:
    ids: list[uuid.UUID] = []
    for c in chunks:
        await run_stage1a_visual(
            session, ctx.object_store, c.video_id, c, models=models, overlap_ms=1000
        )
        ids.append(c.id)
    return ids


async def _run_s1b_test_batch(
    session: Any, chunks: list[ChunkState], models: AudioStageModels, ctx: Any
) -> list[uuid.UUID]:
    ids: list[uuid.UUID] = []
    for c in chunks:
        await run_stage1b_audio(
            session, ctx.object_store, c.video_id, c, models=models, overlap_ms=1000
        )
        ids.append(c.id)
    return ids


async def _run_s2_test_batch(
    session: Any, chunks: list[ChunkState], ctx: Any
) -> list[uuid.UUID]:
    ids: list[uuid.UUID] = []
    for c in chunks:
        await run_stage2_events(session, ctx.object_store, c.video_id, overlap_ms=1000)
        ids.append(c.id)
    return ids


def test_tamil_wer_helper() -> None:
    from eval.phase2_gate import word_error_rate

    assert word_error_rate("வணக்கம் நண்பா", "வணக்கம் நண்பா") == 0.0
    assert word_error_rate("வணக்கம் நண்பா", "வணக்கம்") == pytest.approx(0.5)
    assert word_error_rate("hello world", "hello there") == pytest.approx(0.5)
