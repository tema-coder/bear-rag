"""Redis Streams publisher и cache (REQ-B10)."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from bear.domain.entities import IngestionJob
from bear.domain.errors import ValidationError
from bear.infrastructure.cache.memory import InMemoryCacheStore
from bear.infrastructure.cache.redis import RedisCacheStore
from bear.infrastructure.messaging.memory import InMemoryStreamsPublisher
from bear.infrastructure.messaging.redis_streams import RedisStreamsPublisher


class _FakeRedis:
    def __init__(self) -> None:
        self.added: list[tuple[str, dict[str, str]]] = []
        self.values: dict[str, str] = {}
        self.expires: list[int] = []

    async def xadd(self, stream, fields):
        self.added.append((stream, dict(fields)))
        return b"1-1"

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value, ex):
        self.values[key] = value
        self.expires.append(int(ex))

    async def delete(self, key):
        return 1 if self.values.pop(key, None) is not None else 0


def test_memory_publisher_contract() -> None:
    async def scenario() -> None:
        publisher = InMemoryStreamsPublisher()
        job = IngestionJob(document_id=uuid4(), document_version=2, priority=3)
        message_id = await publisher.publish(job)
        assert message_id.endswith("-1")
        _, fields = publisher.messages[0]
        assert fields["document_id"] == str(job.document_id)
        assert fields["document_version"] == "2"
        assert fields["priority"] == "3"

    asyncio.run(scenario())


def test_redis_publisher_xadd_contract() -> None:
    async def scenario() -> None:
        client = _FakeRedis()
        publisher = RedisStreamsPublisher(client, stream="jobs")
        job = IngestionJob(document_id=uuid4())
        assert await publisher.publish(job) == "1-1"
        stream, fields = client.added[0]
        assert stream == "jobs"
        assert fields["job_id"] == str(job.id)
        assert "secret" not in repr(fields).lower()

    asyncio.run(scenario())


def test_memory_cache_ttl_expiry() -> None:
    async def scenario() -> None:
        now = [100.0]
        cache = InMemoryCacheStore(clock=lambda: now[0])
        await cache.set("k", "v", ttl_s=10)
        assert await cache.get("k") == "v"
        now[0] = 111.0
        assert await cache.get("k") is None
        assert await cache.delete("k") is False

    asyncio.run(scenario())


def test_redis_cache_contract() -> None:
    async def scenario() -> None:
        client = _FakeRedis()
        cache = RedisCacheStore(client)
        await cache.set("k", "v", ttl_s=30)
        assert client.expires == [30]
        assert await cache.get("k") == "v"
        assert await cache.delete("k") is True

    asyncio.run(scenario())


@pytest.mark.parametrize("ttl", [0, -1])
def test_cache_rejects_non_positive_ttl(ttl: int) -> None:
    async def scenario() -> None:
        with pytest.raises(ValidationError):
            await InMemoryCacheStore().set("k", "v", ttl_s=ttl)

    asyncio.run(scenario())
