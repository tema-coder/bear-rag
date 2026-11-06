"""Опциональные integration-тесты MinIO/Redis (маркер ``integration``).

Без переменных окружения модуль пропускается целиком, поэтому обычный
``pytest -m "not integration"`` не требует инфраструктуры.
"""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import pytest

pytestmark = pytest.mark.integration

_MINIO_ENABLED = os.getenv("BEAR_MINIO_INTEGRATION") == "1"
_REDIS_ENABLED = os.getenv("BEAR_REDIS_INTEGRATION") == "1"


@pytest.mark.skipif(not _MINIO_ENABLED, reason="set BEAR_MINIO_INTEGRATION=1")
def test_minio_live_roundtrip() -> None:
    from minio import Minio

    from bear.infrastructure.storage.minio import MinioObjectStorage

    client = Minio(
        os.getenv("BEAR_S3_ENDPOINT", "127.0.0.1:9000"),
        access_key=os.getenv("BEAR_S3_ACCESS_KEY", "bear"),
        secret_key=os.getenv("BEAR_S3_SECRET_KEY", "change-me"),
        secure=os.getenv("BEAR_S3_SECURE", "false").lower() == "true",
    )
    storage = MinioObjectStorage(client, os.getenv("BEAR_S3_BUCKET", "bear"))
    key = f"tenant/it/spaces/it/documents/{uuid4()}/versions/1/original/test.txt"

    async def scenario() -> None:
        await storage.put(key, b"hello", content_type="text/plain")
        assert await storage.get(key) == b"hello"
        assert await storage.delete(key) is True

    asyncio.run(scenario())


@pytest.mark.skipif(not _REDIS_ENABLED, reason="set BEAR_REDIS_INTEGRATION=1")
def test_redis_live_cache_and_stream() -> None:
    from redis.asyncio import Redis

    from bear.domain.entities import IngestionJob
    from bear.infrastructure.cache.redis import RedisCacheStore
    from bear.infrastructure.messaging.redis_streams import RedisStreamsPublisher

    client = Redis.from_url(
        os.getenv("BEAR_REDIS_URL", "redis://127.0.0.1:6379/0"),
        decode_responses=False,
    )

    async def scenario() -> None:
        cache = RedisCacheStore(client)
        await cache.set("bear:it:key", "value", ttl_s=30)
        assert await cache.get("bear:it:key") == "value"
        assert await cache.delete("bear:it:key") is True
        publisher = RedisStreamsPublisher(client, stream="bear:it:jobs")
        message_id = await publisher.publish(IngestionJob(document_id=uuid4()))
        assert message_id
        await client.delete("bear:it:jobs")
        await client.aclose()

    asyncio.run(scenario())
