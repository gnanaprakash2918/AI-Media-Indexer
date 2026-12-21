"""Anonymous tracks are limited to reviewed, non-personal local fixtures."""

from pathlib import Path
from typing import Literal

from sqlalchemy import select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.telemetry import decision

Kind = Literal["voice", "face", "scene", "ocr", "sound", "object"]
OCR_PYTHON = Path(".local/ocr/Scripts/python.exe")
PYTHON = Path(".local/people/Scripts/python.exe")
MAIN_VOICE = Path(".local/pyannote/Scripts/python.exe")
MODELS = {
    "object": {"yolox.onnx": 35858002},
    "sound": {
        "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15/model.onnx": 91932865,
        "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15/class_labels_indices.csv": 14675,
    },
    "face": {"yunet.onnx": 232589},
    "face_comparison": {"sface.onnx": 38696353, "yunet.onnx": 232589},
    "edgeface": {"edgeface_base.onnx": 73084333},
    "wespeaker": {
        "wespeaker_en_voxceleb_resnet34_LM.onnx": 26530589,
        "sherpa-onnx-pyannote-segmentation-3-0/model.onnx": 5992913,
    },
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
    "face": "yunet-2023mar/sface-dbscan-v2",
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


def voice_method():
    requested = settings.voice_grouping
    if requested != "auto":
        return requested
    if (
        MAIN_VOICE.is_file()
        and Path(".local/models/pyannote/ready").is_file()
        and installed("wespeaker")
    ):
        return "main"
    if installed("wespeaker"):
        # ERes2Net forms the initial turns. WeSpeaker independently checks
        # them at grouping time instead of reinforcing its own partition.
        return "hybrid" if installed("eres2net") else "wespeaker"
    return "eres2net"


def voice_available():
    method = voice_method()
    if method == "hybrid":
        return installed("wespeaker") and installed("eres2net")
    if method == "main":
        return (
            MAIN_VOICE.is_file()
            and Path(".local/models/pyannote/ready").is_file()
            and installed("wespeaker")
        )
    return installed("wespeaker" if method == "wespeaker" else "eres2net")


def installed(kind):
    if kind == "voice":
        return voice_available()
    if kind == "eres2net":
        kind = "voice"
    if kind == "buffalo_l":
        root = Path.home() / ".insightface" / "models" / "buffalo_l"
        packages = PYTHON.parents[1] / "Lib/site-packages"
        try:
            return (
                PYTHON.is_file()
                and all(
                    (packages / name / "__init__.py").is_file()
                    for name in ("onnxruntime", "hdbscan", "sklearn")
                )
                and (root / "det_10g.onnx").stat().st_size == 16923827
                and (root / "w600k_r50.onnx").stat().st_size == 174383860
            )
        except OSError:
            return False
    if kind == "ocr":
        from indexer.providers.ocr import MODEL_HASHES

        base = OCR_PYTHON.parents[1] / "Lib/site-packages/rapidocr_onnxruntime/models"
        return OCR_PYTHON.is_file() and all((base / name).is_file() for name in MODEL_HASHES)
    if kind == "scene":
        return True
    if kind == "edgeface":
        runtime = PYTHON.parents[1] / "Lib/site-packages/onnxruntime/__init__.py"
        if not runtime.is_file():
            return False
    if (
        kind == "face_comparison"
        and not (PYTHON.parents[1] / "Lib/site-packages/sklearn/__init__.py").is_file()
    ):
        return False
    try:
        return PYTHON.is_file() and all(
            (Path(".local/models/people") / name).stat().st_size == size
            for name, size in MODELS[kind].items()
        )
    except (OSError, KeyError):
        return False


def reviewed_purposes(reviews, durations, epoch):
    """Apply the whole-record rule to each purpose in a single locked snapshot."""
    allowed: dict = {}
    incomplete: set = set()
    blocked: set = set()
    for review in reviews:
        key = review.revision_id
        if key not in durations:
            continue
        # A participant or withdrawal on any interval overrides all analyses.
        if review.participant_id is not None or review.decision != "nonpersonal":
            blocked.add(key)
        elif review.epoch == epoch:
            if review.start_ms != 0 or review.end_ms != durations[key]:
                incomplete.add((key, review.purpose))
            else:
                allowed.setdefault(key, set()).add(review.purpose)
    for revision, purpose in incomplete:
        if revision in allowed:
            allowed[revision].discard(purpose)
    return {
        key: purposes
        for key, purposes in allowed.items()
        if key not in blocked and {"process", "search", "playback"} <= purposes
    }


async def approved_purposes(db, user, revisions):
    """No permission is cached across transactions, requests or pages."""
    if (
        not revisions
        or settings.auth_mode != "local"
        or settings.profile != "fixture"
        or settings.object_backend != "local"
    ):
        return {}
    r, lib = t.revisions.c, t.libraries.c
    current = await db.execute(
        select(r.id, r.duration_ms)
        .select_from(t.libraries.join(t.revisions, lib.id == r.library_id))
        .where(within(t.revisions, user), r.id.in_(revisions), lib.epoch == user["epoch"])
        .order_by(r.id)
        .with_for_update(read=True)
    )
    durations = {row.id: row.duration_ms for row in current}
    if not durations or await db.scalar(
        select(t.denials.c.id).where(within(t.denials, user)).limit(1)
    ):
        return {}
    c = t.reviews.c
    reviews = await db.execute(
        select(
            c.revision_id, c.epoch, c.participant_id, c.decision, c.purpose, c.start_ms, c.end_ms
        ).where(within(t.reviews, user), c.revision_id.in_(durations.keys()))
    )
    return reviewed_purposes(reviews, durations, user["epoch"])


@decision
async def permitted(db, user, revision, kind=None):
    approved = await approved_purposes(db, user, [revision])
    return revision in approved and (kind is None or kind in approved[revision])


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
