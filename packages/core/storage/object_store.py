from __future__ import annotations

import asyncio
import shutil
from pathlib import Path, PurePosixPath
from typing import Any

import boto3  # type: ignore[import-untyped]
from botocore.config import Config  # type: ignore[import-untyped]
from botocore.exceptions import ClientError  # type: ignore[import-untyped]

from packages.core.config import Settings


def _sanitize_key(key: str) -> PurePosixPath:
    normalized = key.replace("\\", "/").lstrip("/")
    pure = PurePosixPath(normalized)
    if not normalized or ".." in pure.parts or pure.is_absolute():
        raise ValueError(f"Invalid object store key: {key!r}")
    return pure


class LocalObjectStore:
    """Filesystem-backed ObjectStore for local runs and deterministic tests."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        rel = _sanitize_key(key)
        target = (self.root_dir / Path(*rel.parts)).resolve()
        if self.root_dir not in target.parents and target != self.root_dir:
            raise ValueError(f"Key escapes storage root: {key!r}")
        return target

    async def put_object(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        del content_type
        target = self._resolve(key)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.tmp")
            tmp.write_bytes(data)
            tmp.replace(target)

        await asyncio.to_thread(_write)

    async def get_object(self, key: str) -> bytes:
        target = self._resolve(key)

        def _read() -> bytes:
            if not target.is_file():
                raise FileNotFoundError(f"Object not found: {key}")
            return target.read_bytes()

        return await asyncio.to_thread(_read)

    async def put_file(
        self,
        key: str,
        src_path: Path | str,
        content_type: str = "application/octet-stream",
    ) -> None:
        del content_type
        target = self._resolve(key)
        src = Path(src_path)

        def _copy() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.tmp")
            shutil.copyfile(src, tmp)
            tmp.replace(target)

        await asyncio.to_thread(_copy)

    async def get_file(self, key: str, dst_path: Path | str) -> Path:
        target = self._resolve(key)
        dst = Path(dst_path)

        def _copy() -> Path:
            if not target.is_file():
                raise FileNotFoundError(f"Object not found: {key}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, dst)
            return dst

        return await asyncio.to_thread(_copy)

    async def exists(self, key: str) -> bool:
        target = self._resolve(key)
        return await asyncio.to_thread(target.is_file)

    async def delete_object(self, key: str) -> None:
        target = self._resolve(key)

        def _delete() -> None:
            if target.is_file():
                target.unlink()

        await asyncio.to_thread(_delete)


class S3ObjectStore:
    """S3-compatible ObjectStore backed by boto3 for MinIO or AWS S3."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region_name: str = "us-east-1",
        auto_create_bucket: bool = True,
        client: Any = None,
    ) -> None:
        self.bucket = bucket
        self.auto_create_bucket = auto_create_bucket
        if client is not None:
            self._client = client
        else:
            self._client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region_name,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
            )

    def _ensure_bucket_sync(self) -> None:
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchBucket", "NotFound"}:
                self._client.create_bucket(Bucket=self.bucket)
            else:
                raise

    async def ensure_bucket(self) -> None:
        await asyncio.to_thread(self._ensure_bucket_sync)

    async def put_object(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        clean_key = str(_sanitize_key(key))

        def _put() -> None:
            if self.auto_create_bucket:
                self._ensure_bucket_sync()
            self._client.put_object(
                Bucket=self.bucket,
                Key=clean_key,
                Body=data,
                ContentType=content_type,
            )

        await asyncio.to_thread(_put)

    async def get_object(self, key: str) -> bytes:
        clean_key = str(_sanitize_key(key))

        def _get() -> bytes:
            try:
                resp = self._client.get_object(Bucket=self.bucket, Key=clean_key)
                body = resp["Body"]
                try:
                    return bytes(body.read())
                finally:
                    body.close()
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code in {"404", "NoSuchKey", "NotFound"}:
                    raise FileNotFoundError(f"Object not found: {key}") from exc
                raise

        return await asyncio.to_thread(_get)

    async def put_file(
        self,
        key: str,
        src_path: Path | str,
        content_type: str = "application/octet-stream",
    ) -> None:
        clean_key = str(_sanitize_key(key))
        src = str(src_path)

        def _upload() -> None:
            if self.auto_create_bucket:
                self._ensure_bucket_sync()
            self._client.upload_file(
                src,
                self.bucket,
                clean_key,
                ExtraArgs={"ContentType": content_type},
            )

        await asyncio.to_thread(_upload)

    async def get_file(self, key: str, dst_path: Path | str) -> Path:
        clean_key = str(_sanitize_key(key))
        dst = Path(dst_path)

        def _download() -> Path:
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._client.download_file(self.bucket, clean_key, str(dst))
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code in {"404", "NoSuchKey", "NotFound"}:
                    raise FileNotFoundError(f"Object not found: {key}") from exc
                raise
            return dst

        return await asyncio.to_thread(_download)

    async def exists(self, key: str) -> bool:
        clean_key = str(_sanitize_key(key))

        def _head() -> bool:
            try:
                self._client.head_object(Bucket=self.bucket, Key=clean_key)
                return True
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code in {"404", "NoSuchKey", "NotFound"}:
                    return False
                raise

        return await asyncio.to_thread(_head)

    async def delete_object(self, key: str) -> None:
        clean_key = str(_sanitize_key(key))
        await asyncio.to_thread(
            self._client.delete_object,
            Bucket=self.bucket,
            Key=clean_key,
        )


def create_object_store(settings: Settings | None = None) -> S3ObjectStore | LocalObjectStore:
    """Instantiate the configured ObjectStore backend."""
    cfg = settings or Settings()
    if cfg.storage_backend == "local":
        return LocalObjectStore(cfg.local_storage_path)
    return S3ObjectStore(
        bucket=cfg.minio_bucket,
        endpoint_url=cfg.minio_endpoint or None,
        access_key=cfg.minio_access_key,
        secret_key=cfg.minio_secret_key,
        region_name=cfg.s3_region,
    )


__all__ = ["LocalObjectStore", "S3ObjectStore", "create_object_store"]
