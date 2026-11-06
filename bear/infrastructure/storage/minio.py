"""MinIO-адаптер ``ObjectStorage`` (REQ-B9, Приложение G).

Синхронный клиент ``minio`` вызывается через ``asyncio.to_thread``. Ключи
проверяются до любого запроса; presigned TTL ограничен 900 секундами.
Сообщения ошибок не содержат endpoint, ключей доступа или имени бакета.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
from collections.abc import AsyncIterator
from datetime import timedelta

from bear.domain.entities import StoredObject
from bear.domain.errors import (
    NotFoundError,
    ObjectStorageUnavailableError,
    ValidationError,
)
from bear.infrastructure.storage.keys import validate_object_key

__all__ = ["MAX_PRESIGNED_TTL_S", "MinioObjectStorage"]

MAX_PRESIGNED_TTL_S = 900
_STREAM_CHUNK = 1024 * 1024
_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NoSuchBucket", "NoSuchObject"})


def _validate_ttl(expires_s: int) -> int:
    ttl = int(expires_s)
    if ttl < 1 or ttl > MAX_PRESIGNED_TTL_S:
        raise ValidationError(
            f"presigned URL TTL must be between 1 and {MAX_PRESIGNED_TTL_S} seconds"
        )
    return ttl


class MinioObjectStorage:
    """Реализация ``ObjectStorage`` поверх клиента MinIO."""

    def __init__(self, client, bucket: str) -> None:
        if not isinstance(bucket, str) or not bucket.strip():
            raise ValidationError("S3 bucket must be a non-empty string")
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_settings(cls, settings) -> MinioObjectStorage:
        from minio import Minio

        endpoint = (settings.s3_endpoint or "").strip()
        access_key = settings.s3_access_key_value
        secret_key = settings.s3_secret_key_value
        if not endpoint or not access_key or secret_key is None:
            raise ValidationError("MinIO endpoint and credentials are required")
        client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=bool(settings.s3_secure),
            region=settings.s3_region or None,
        )
        return cls(client, settings.s3_bucket)

    async def put(self, key: str, data: bytes, *, content_type: str) -> StoredObject:
        valid_key = validate_object_key(key)
        payload = bytes(data)
        checksum = hashlib.sha256(payload).hexdigest()

        def _put() -> None:
            self._client.put_object(
                self._bucket,
                valid_key,
                io.BytesIO(payload),
                length=len(payload),
                content_type=str(content_type),
            )

        await self._run(_put, "object storage put failed")
        return StoredObject(
            object_key=valid_key,
            mime_type=str(content_type),
            size=len(payload),
            checksum=checksum,
        )

    async def get(self, key: str) -> bytes:
        valid_key = validate_object_key(key)

        def _get() -> bytes:
            response = self._client.get_object(self._bucket, valid_key)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()

        return await self._run(_get, "object storage get failed")

    async def open_stream(self, key: str) -> AsyncIterator[bytes]:
        valid_key = validate_object_key(key)
        try:
            response = await asyncio.to_thread(
                self._client.get_object, self._bucket, valid_key
            )
        except Exception as exc:  # noqa: BLE001 - трансляция без секретов
            self._raise_unavailable(exc, "object storage stream failed")
        iterator = response.stream(_STREAM_CHUNK)
        try:
            while True:
                chunk = await asyncio.to_thread(next, iterator, None)
                if chunk is None:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(response.close)
            await asyncio.to_thread(response.release_conn)

    async def delete(self, key: str) -> bool:
        valid_key = validate_object_key(key)

        def _delete() -> bool:
            try:
                self._client.remove_object(self._bucket, valid_key)
            except Exception as exc:
                if getattr(exc, "code", None) in _NOT_FOUND_CODES:
                    return False
                raise
            return True

        return await self._run(_delete, "object storage delete failed")

    async def presigned_url(self, key: str, *, expires_s: int = 900) -> str:
        valid_key = validate_object_key(key)
        ttl = _validate_ttl(expires_s)

        def _presign() -> str:
            return self._client.presigned_get_object(
                self._bucket,
                valid_key,
                expires=timedelta(seconds=ttl),
            )

        return await self._run(_presign, "object storage presign failed")

    # ------------------------------------------------------------------
    async def _run(self, func, message: str):
        try:
            return await asyncio.to_thread(func)
        except (NotFoundError, ValidationError):
            raise
        except Exception as exc:  # noqa: BLE001 - без URL/ключей в тексте
            self._raise_unavailable(exc, message)

    @staticmethod
    def _raise_unavailable(exc: Exception, message: str) -> None:
        if getattr(exc, "code", None) in _NOT_FOUND_CODES:
            raise NotFoundError("object not found") from exc
        raise ObjectStorageUnavailableError(message) from exc
