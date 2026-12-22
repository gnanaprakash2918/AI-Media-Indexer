"""Explicit installer. Serving and indexing never download files."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen

BASE = Path(".local/models/people")
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEG = "sherpa-onnx-pyannote-segmentation-3-0"
SOUND = "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
SOUND_URL = SHERPA + "audio-tagging-models/" + SOUND + ".tar.bz2"
WESPEAKER = "wespeaker_en_voxceleb_resnet34_LM.onnx"
FILES = {
    WESPEAKER: (
        "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
        SHERPA + "speaker-recongition-models/" + WESPEAKER,
    ),
    "edgeface_base.onnx": (
        "b56942f072c67385f44734b9458b0ccc4a2226888a113f77e0c802ad0c77b4c3",
        "https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_base.onnx",
    ),
    "yolox.onnx": (
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
    ),
    SOUND + "/model.onnx": (
        "e61bdfaab92b48bc51209c0da91621fb8d89d1564bb5bb38be6e4a4380c1ed34",
        SOUND_URL,
    ),
    SOUND + "/class_labels_indices.csv": (
        "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
        SOUND_URL,
    ),
    "sface.onnx": (
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
    "yunet.onnx": (
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    SEG + "/model.onnx": (
        "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        SHERPA + "speaker-segmentation-models/" + SEG + ".tar.bz2",
    ),
    "speaker.onnx": (
        "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
        SHERPA
        + "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    ),
}
WEIGHTS = {
    "object": ["yolox.onnx"],
    "sound": [SOUND + "/model.onnx", SOUND + "/class_labels_indices.csv"],
    "comparison": ["sface.onnx", "yunet.onnx"],
    "edgeface": ["edgeface_base.onnx"],
    "face": ["yunet.onnx"],
    "wespeaker": [SEG + "/model.onnx", WESPEAKER],
    "voice": [SEG + "/model.onnx", "speaker.onnx"],
}


def ready(kind):
    try:
        for name in WEIGHTS[kind]:
            with (BASE / name).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != FILES[name][0]:
                    return False
        return True
    except (KeyError, OSError):
        return False


def install(only=None):
    archives = {}
    if isinstance(only, str):
        only = (only,)
    for name, (expected, url) in FILES.items():
        if only is not None and name not in only:
            continue
        if only is None and name == "edgeface_base.onnx" and not enhanced():
            continue
        path = BASE / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        if url not in archives:
            with urlopen(url, timeout=90) as response:
                archives[url] = response.read(120 * 1024**2)
        payload = archives[url]
        if url.endswith(".tar.bz2"):
            if hashlib.sha256(payload).hexdigest() != (
                "07e2fafcdcbc461f2816188d9b0bbafced12584030cf67d5652e549ef256a2c6"
                if url == SOUND_URL
                else "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"
            ):
                raise ValueError("Unexpected archive")
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:bz2") as archive:
                model = archive.extractfile(name)
                if not model:
                    raise ValueError("Missing weight")
                payload = model.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Unexpected model revision")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(path)


def enhanced():
    return (BASE / "edgeface_base.onnx").exists()


if __name__ == "__main__":
    if sys.argv[1:] == ["install"]:
        install()
    if sys.argv[1:] == ["edgeface"]:
        install("edgeface_base.onnx")
    if sys.argv[1:] == ["wespeaker"]:
        install(WESPEAKER)
    for kind in WEIGHTS:
        if kind == "wespeaker" and not (BASE / WESPEAKER).exists():
            continue
        if kind == "edgeface" and not enhanced():
            continue
        if not ready(kind):
            sys.exit(f"Missing or invalid {kind} weights")
        print(kind, "verified")
