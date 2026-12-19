"""Run a provider in its own local interpreter. Sharing the CUDA DLLs avoids global PATH changes."""

import os
import sys
from pathlib import Path


def setup():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if os.name == "nt":
        libraries = list((Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"))
        os.environ["PATH"] = os.pathsep.join([*(str(d) for d in libraries), os.environ["PATH"]])
        return [os.add_dll_directory(str(d)) for d in libraries]
    return []
