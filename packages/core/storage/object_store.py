from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Protocol


class ObjectStore(Protocol):
    """Minimal storage interface supporting Local FS and S3-compatible backends."""

    async def put_bytes(self, key: str, data: bytes) -> str: ...
    async def get_bytes(self, key: str) -> bytes: ...
    async def put_file(self, key: str, src_path: Path | str) -> str: ...
    async def get_file(self, key: str, dst_path: Path | str) -> Path: ...
    async def exists(self, key: str) -> bool: ...
    async def delete(self, key: str) -> None: ...


class LocalObjectStore:
    """Path-safe local filesystem ObjectStore."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_key(self, key: str) -> Path:
        clean_key = key.lstrip("/\\")
        target = (self.root / clean_key).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Unsafe object key escapes root: {key!r}")
        return target

    async def put_bytes(self, key: str, data: bytes) -> str:
        target = self.resolve_key(key)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)
        return key

    async def get_bytes(self, key: str) -> bytes:
        target = self.resolve_key(key)
        return await asyncio.to_thread(target.read_bytes)

    async def put_file(self, key: str, src_path: Path | str) -> str:
        target = self.resolve_key(key)
        src = Path(src_path)

        def _copy() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)

        await asyncio.to_thread(_copy)
        return key

    async def get_file(self, key: str, dst_path: Path | str) -> Path:
        target = self.resolve_key(key)
        dst = Path(dst_path)

        def _copy() -> Path:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, dst)
            return dst

        return await asyncio.to_thread(_copy)

    async def exists(self, key: str) -> bool:
        target = self.resolve_key(key)
        return await asyncio.to_thread(target.exists)

    async def delete(self, key: str) -> None:
        target = self.resolve_key(key)

        def _unlink() -> None:
            if target.exists():
                target.unlink()

        await asyncio.to_thread(_unlink)
