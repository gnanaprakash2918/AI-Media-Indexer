"""Anonymous tracks are limited to reviewed, non-personal local fixtures."""

from pathlib import Path
from typing import Literal

from sqlalchemy import select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.policy.decide import decide

Kind = Literal["voice", "face", "scene", "ocr", "sound", "object"]
OCR_PYTHON = Path(".local/ocr/Scripts/python.exe")
PYTHON = Path(".local/people/Scripts/python.exe")
MODELS = {
    "object": {"yolox.onnx": 35858002},
    "sound": {
        "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15/model.onnx": 91932865,
        "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15/class_labels_indices.csv": 14675,
    },
    "face": {"yunet.onnx": 232589},
    "face_comparison": {"sface.onnx": 38696353, "yunet.onnx": 232589},
    "voice": {
        "speaker.onnx": 39593762,
        "sherpa-onnx-pyannote-segmentation-3-0/model.onnx": 5992913,
    },
}
METHODS = {
    "object": "yolox-s-202211/iou-v1",
    "sound": "zipformer-small-20240415/3s-active-v2",
    "ocr": "pp-ocrv4/rapidocr-1.4.4-sampled",
    "scene": "rgb-cut-64x36/v1",
    "face": "yunet-2023mar/iou-v1",
    "voice": "pyannote-3.0+eres2net-16k/turns-v1",
}
STREAMS = {
    "object": "video",
    "sound": "audio",
    "ocr": "video",
    "mask": "video",
    "scene": "video",
    "face": "video",
    "voice": "audio",
}


def installed(kind):
    if kind == "ocr":
        from indexer.providers.ocr import MODEL_HASHES

        base = OCR_PYTHON.parents[1] / "Lib/site-packages/rapidocr_onnxruntime/models"
        return OCR_PYTHON.is_file() and all((base / name).is_file() for name in MODEL_HASHES)
    if kind == "scene":
        return True
    try:
        return PYTHON.is_file() and all(
            (Path(".local/models/people") / name).stat().st_size == size
            for name, size in MODELS[kind].items()
        )
    except (OSError, KeyError):
        return False


async def permitted(db, user, revision, kind=None):
    if (
        settings.auth_mode != "local"
        or settings.profile != "fixture"
        or settings.object_backend != "local"
    ):
        return False
    if await db.scalar(select(t.denials.c.id).where(within(t.denials, user)).limit(1)):
        return False
    # A purpose-specific analysis review cannot override a participant record,
    # an unknown interval, or a withdrawal.
    r = t.reviews.c
    if await db.scalar(
        select(r.id)
        .where(
            within(t.reviews, user),
            r.revision_id == revision,
            (r.participant_id.is_not(None)) | (r.decision != "nonpersonal"),
        )
        .limit(1)
    ):
        return False
    for purpose in ("process", "search", "playback", *([kind] if kind else [])):
        if not await decide(db, user, revision, purpose, None, user["epoch"]):
            return False
    return True


async def approve_track(db, user, revision, duration, kind: Kind):
    await db.execute(
        t.reviews.insert().values(
            **scope(user),
            revision_id=revision,
            reviewer=user["principal_id"],
            purpose=kind,
            modality=kind,
            decision="nonpersonal",
            start_ms=0,
            end_ms=duration,
            epoch=user["epoch"],
        )
    )
