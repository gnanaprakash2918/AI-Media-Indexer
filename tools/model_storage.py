"""Lossless, opt-in Windows compression for verified model files."""

import ctypes
import os
import subprocess
import zlib
from ctypes import wintypes
from pathlib import Path

from tools import weights

MIB = 1024 * 1024


def allocated(path: Path) -> int:
    if os.name != "nt":
        raise RuntimeError("Model file compression requires Windows and an NTFS volume.")
    size = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
    size.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    size.restype = wintypes.DWORD
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = size(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) | low


def change(path: Path, expand: bool):
    command = Path(os.environ["SystemRoot"]) / "System32" / "compact.exe"
    flags = ["/U", "/EXE"] if expand else ["/C", "/EXE:XPRESS16K"]
    subprocess.run([str(command), *flags, "/Q", str(path)], check=True)


def compressible(path: Path, size: int) -> bool:
    # Avoid rewriting high-entropy weights for negligible savings.
    with path.open("rb") as stream:
        stream.seek(size // 3)
        sample = stream.read(MIB)
    return len(zlib.compress(sample, 1)) < 0.88 * len(sample)


def resize(files, *, expand: bool):
    root = weights.ROOT.resolve()
    before = after = count = 0
    seen = set()
    for path, spec in files:
        resolved = path.resolve(strict=True)
        if resolved in seen or not resolved.is_relative_to(root) or path.is_symlink():
            continue
        seen.add(resolved)
        stat = resolved.stat()
        if stat.st_nlink != 1 or stat.st_size < MIB:
            continue
        size = allocated(resolved)
        before += size
        if expand or (size >= stat.st_size and compressible(resolved, stat.st_size)):
            change(resolved, expand)
            if not weights.verify(resolved, spec):
                raise ValueError(f"Model verification failed after storage change: {path.name}")
            new_size = allocated(resolved)
            if new_size != size:
                count += 1
            size = new_size
        after += size
    print(
        f"Eligible files used {before:,} bytes before and {after:,} bytes after. "
        f"Changed {count} files."
    )
