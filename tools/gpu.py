"""Run a provider in its own local interpreter. Sharing the CUDA DLLs avoids global PATH changes."""

import os
import subprocess
import sys
from pathlib import Path


def free_memory():
    try:
        return int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1,
                stderr=subprocess.DEVNULL,
            )
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def setup():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if os.name == "nt":
        libraries = list((Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"))
        os.environ["PATH"] = os.pathsep.join([*(str(d) for d in libraries), os.environ["PATH"]])
        return [os.add_dll_directory(str(d)) for d in libraries]
    return []
