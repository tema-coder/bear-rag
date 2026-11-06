"""Redis ``CacheStore`` (REQ-B10): get/set с TTL/delete."""

from __future__ import annotations

from bear.domain.errors import ValidationError

__all__ = ["RedisCacheStore"]


class RedisCacheStore:
    """Простой key-value cache поверх ``redis.asyncio.Redis``."""

    def __init__(self, client) -> None:
        self._client = client

    async def get(self, key: str) -> str | None:
        value = await self._client.get(_key(key))
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    async def set(self, key: str, value: str, *, ttl_s: int) -> None:
        ttl = int(ttl_s)
        if ttl < 1:
            raise ValidationError("cache TTL must be >= 1 second")
        await self._client.set(_key(key), str(value), ex=ttl)

    async def delete(self, key: str) -> bool:
        return bool(await self._client.delete(_key(key)))


def _key(key: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValidationError("cache key must be a non-empty string")
    return key
