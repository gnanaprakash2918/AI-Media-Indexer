import numpy as np

from indexer.providers.asr import activity, stitch, word_times


def test_speech():
    assert list(activity(np.zeros(32000, dtype=np.int16))) == []
    assert list(activity(np.full(32000, 25, dtype=np.int16)))
    assert word_times(5760000000, 0.1, 0.3) == (5760001600, 5760004800)
    assert list(stitch([(1, 3, "மீ"), (1, 3, "மீ"), (3, 4, "மீ")])) == [(1, 3, "மீ"), (3, 4, "மீ")]


def test_windows_keep_source_sample_origins_and_partial_tail():
    import io

    from tools.speech_windows import pcm_windows

    signal = np.arange(23, dtype="<i2")
    windows = list(pcm_windows(io.BytesIO(signal.tobytes()), 10, 2))
    assert [(w.origin, w.start, w.end, len(w.audio)) for w in windows] == [
        (0, 0, 10, 12),
        (8, 10, 20, 14),
        (18, 20, 23, 5),
    ]
    assert np.array_equal(
        np.concatenate([w.audio[w.start - w.origin : w.end - w.origin] for w in windows]),
        signal / 32768,
    )
    assert list(pcm_windows(io.BytesIO(b""), 10, 2)) == []


def test_crossing_words_are_owned_once_and_the_same_word_can_repeat():
    from types import SimpleNamespace

    from tools.speech_windows import Window, owned

    def segment(offset):
        words = [
            SimpleNamespace(start=s - offset, end=e - offset, word=" go")
            for s, e in [(9.7, 9.9), (9.9, 10.1), (10.2, 10.4)]
        ]
        return SimpleNamespace(start=9.7 - offset, end=10.4 - offset, text="go go go", words=words)

    first = Window(0, 0, 160000, None)
    second = Window(128000, 160000, 320000, None)
    assert owned(segment(0), first) == (9700, 9900, "go")
    assert owned(segment(8), second) == (9900, 10400, "go go")


def test_language_routed_per_window_and_original_clock_preserved():
    import io
    from types import SimpleNamespace

    from tools.speech_windows import pcm_windows, transcribe

    class Model:
        def transcribe(self, audio, **kwargs):
            lang = kwargs["language"]
            return [
                SimpleNamespace(
                    words=[],
                    start=0.25,
                    end=0.5,
                    text=lang,
                    avg_logprob=-0.3,
                    compression_ratio=1.2,
                )
            ], SimpleNamespace(language=lang)

    samples = np.concatenate([np.ones(16000, dtype="<i2"), np.full(16000, 5, dtype="<i2")])
    windows = pcm_windows(io.BytesIO(samples.tobytes()), 16000, 0)
    progress = []
    result = transcribe(
        Model(),
        windows,
        "und",
        lambda model, audio: "ta" if audio.max() > 0.0001 else "en",
        lambda t, n: progress.append(t),
    )
    assert result["cues"] == [(250, 500, "en"), (1250, 1500, "ta")]
    assert result["cue_languages"] == ["en", "ta"]
    assert progress == sorted(progress) and progress[-1] == 2000


async def test_decode_long_signal_and_store_individual_cue_languages(tmp_path):
    import asyncio
    import subprocess
    from types import SimpleNamespace
    from uuid import uuid4

    from indexer.db import tables as t
    from indexer.worker.stages.index import save_cues
    from tools.speech_windows import long_recording

    path = tmp_path / "ten-minutes-and-two-seconds.wav"
    await asyncio.to_thread(
        subprocess.run,
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=550:sample_rate=16000:duration=602",
            str(path),
        ],
        check=True,
    )
    sizes = []

    class Model:
        def transcribe(self, audio, **kwargs):
            sizes.append(len(audio))
            code = kwargs["language"]
            at = 599 if len(sizes) == 1 else 5.5
            return [
                SimpleNamespace(
                    start=at,
                    end=at + 0.4,
                    text="hello" if code == "en" else "வணக்கம்",
                    words=[],
                    avg_logprob=-0.2,
                    compression_ratio=1.2,
                )
            ], SimpleNamespace(language=code)

    votes = iter(["en", "ta"])
    data = await asyncio.to_thread(
        long_recording, Model(), path, "und", lambda *_: next(votes), lambda *_: None
    )
    assert sizes == [602 * 16000, 7 * 16000]
    assert data["cues"] == [(599000, 599400, "hello"), (600500, 600900, "வணக்கம்")]
    rows = []

    class Capture:
        async def execute(self, stmt, batch):
            if stmt.table is t.observations:
                rows.extend(batch)

    source = {"revision_id": uuid4(), "library_id": uuid4(), "tenant_id": uuid4()}
    cues = [(*cue, code) for cue, code in zip(data["cues"], data["cue_languages"], strict=True)]
    await save_cues(Capture(), source, cues, uuid4(), uuid4(), "whisper", data["language"], False)
    assert [(r["start_ms"], r["language"]) for r in rows] == [(599000, "en"), (600500, "ta")]
