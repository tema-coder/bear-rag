"""ObjectStorage: ключи, TTL, MinIO/InMemory (REQ-B9)."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import timedelta

import pytest

from bear.domain.errors import (
    ObjectStorageUnavailableError,
    ValidationError,
)
from bear.infrastructure.storage.keys import document_object_key, validate_object_key
from bear.infrastructure.storage.memory import InMemoryObjectStorage
from bear.infrastructure.storage.minio import MinioObjectStorage


class _Response:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.closed = False

    def read(self) -> bytes:
        return self._data

    def stream(self, size: int):
        for offset in range(0, len(self._data), size):
            yield self._data[offset : offset + size]

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        pass


class _FakeMinio:
    def __init__(self, *, fail: bool = False) -> None:
        self.items: dict[str, bytes] = {}
        self.fail = fail
        self.presigned: list[timedelta] = []

    def put_object(self, bucket, key, data, length, content_type):
        if self.fail:
            raise RuntimeError("boom http://secret-endpoint")
        self.items[key] = data.read(length)

    def get_object(self, bucket, key):
        if key not in self.items:
            raise _S3Error("NoSuchKey")
        return _Response(self.items[key])

    def remove_object(self, bucket, key):
        if key not in self.items:
            raise _S3Error("NoSuchKey")
        del self.items[key]

    def presigned_get_object(self, bucket, key, expires):
        self.presigned.append(expires)
        return f"http://signed/{key}?expires={int(expires.total_seconds())}"


class _S3Error(Exception):
    def __init__(self, code: str) -> None:
        super().__init__("s3 error")
        self.code = code


def _key() -> str:
    return document_object_key(
        tenant_id="t1",
        space_id="s1",
        document_id="d1",
        version=3,
        filename="report.docx",
    )


def test_architecture_key_has_expected_shape() -> None:
    assert _key() == (
        "tenant/t1/spaces/s1/documents/d1/versions/3/original/report.docx"
    )


@pytest.mark.parametrize(
    "key",
    ["../secret", "/etc/passwd", "a//b", "a/./b", "a\\b", "", "a/../b"],
)
def test_unsafe_keys_are_rejected(key: str) -> None:
    with pytest.raises(ValidationError):
        validate_object_key(key)


def test_inmemory_roundtrip_and_presigned_ttl() -> None:
    async def scenario() -> None:
        storage = InMemoryObjectStorage()
        key = _key()
        stored = await storage.put(key, b"hello", content_type="text/plain")
        assert stored.size == 5
        assert stored.checksum == hashlib.sha256(b"hello").hexdigest()
        assert await storage.get(key) == b"hello"
        assert b"".join([chunk async for chunk in storage.open_stream(key)]) == b"hello"
        url = await storage.presigned_url(key, expires_s=60)
        assert "expires=60" in url
        assert await storage.delete(key) is True
        assert await storage.delete(key) is False

    asyncio.run(scenario())


def test_inmemory_presigned_ttl_is_bounded() -> None:
    async def scenario() -> None:
        storage = InMemoryObjectStorage()
        key = _key()
        await storage.put(key, b"x", content_type="text/plain")
        with pytest.raises(ValidationError):
            await storage.presigned_url(key, expires_s=901)

    asyncio.run(scenario())


def test_minio_adapter_roundtrip_presign_and_stream() -> None:
    async def scenario() -> None:
        client = _FakeMinio()
        storage = MinioObjectStorage(client, "bear")
        key = _key()
        stored = await storage.put(key, b"payload", content_type="text/plain")
        assert stored.object_key == key
        assert await storage.get(key) == b"payload"
        assert b"".join([chunk async for chunk in storage.open_stream(key)]) == b"payload"
        url = await storage.presigned_url(key, expires_s=120)
        assert "expires=120" in url
        assert client.presigned[0] == timedelta(seconds=120)
        assert await storage.delete(key) is True
        assert await storage.delete(key) is False

    asyncio.run(scenario())


def test_minio_key_is_validated_before_client_call() -> None:
    async def scenario() -> None:
        client = _FakeMinio()
        storage = MinioObjectStorage(client, "bear")
        with pytest.raises(ValidationError):
            await storage.put("../x", b"x", content_type="text/plain")
        assert client.items == {}

    asyncio.run(scenario())


def test_minio_errors_do_not_leak_endpoint() -> None:
    async def scenario() -> None:
        storage = MinioObjectStorage(_FakeMinio(fail=True), "bear")
        with pytest.raises(ObjectStorageUnavailableError) as excinfo:
            await storage.put(_key(), b"x", content_type="text/plain")
        assert "secret-endpoint" not in str(excinfo.value)

    asyncio.run(scenario())


def test_minio_presigned_ttl_is_bounded() -> None:
    async def scenario() -> None:
        storage = MinioObjectStorage(_FakeMinio(), "bear")
        with pytest.raises(ValidationError):
            await storage.presigned_url(_key(), expires_s=0)

    asyncio.run(scenario())
