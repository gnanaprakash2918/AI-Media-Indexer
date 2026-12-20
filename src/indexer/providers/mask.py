"""Pinned local weights for the short-clip SAM 2.1 processor."""

import hashlib
from pathlib import Path

REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
CHECKSUMS = {
    "config.json": "860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
    "model.safetensors": "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
    "preprocessor_config.json": "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
    "processor_config.json": "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
    "video_preprocessor_config.json": "9fccfe5f464ec38c2f236d0e6a68e95511c80c22132fc2fa4b9f7b65f24fad95",
}


def verify(root):
    for name, digest in CHECKSUMS.items():
        with (root / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Invalid local SAM asset")


ROOT = Path(".local/models/sam2-tiny")
GPU = Path(".local/masks-gpu/Scripts/python.exe")
PYTHON = (
    GPU
    if GPU.is_file() and (GPU.parents[1] / "verified").is_file()
    else Path(".local/masks/Scripts/python.exe")
)


def installed():
    return PYTHON.is_file() and all((ROOT / name).is_file() for name in CHECKSUMS)


def install():
    from urllib.request import urlopen

    ROOT.mkdir(parents=True, exist_ok=True)
    for name, digest in CHECKSUMS.items():
        dest = ROOT / name
        if dest.is_file():
            with dest.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == digest:
                    continue
        with urlopen(
            f"https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/{REVISION}/{name}",
            timeout=120,
        ) as response:
            data = response.read(160000000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Invalid SAM artifact")
        part = dest.with_suffix(".part")
        part.write_bytes(data)
        part.replace(dest)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["install"]:
        install()
    verify(ROOT)
    print("SAM 2.1 Tiny assets verified")
