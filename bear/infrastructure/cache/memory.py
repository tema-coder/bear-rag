"""In-memory ``CacheStore`` с TTL (REQ-B10)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from bear.domain.errors import ValidationError

__all__ = ["InMemoryCacheStore"]


@dataclass(frozen=True, slots=True)
class _Entry:
    value: str
    expires_at: float


class InMemoryCacheStore:
    """TTL-cache в памяти; часы инъектируются для детерминированных тестов."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._items: dict[str, _Entry] = {}
        self._lock = threading.Lock()

    async def get(self, key: str) -> str | None:
        valid_key = _key(key)
        with self._lock:
            entry = self._items.get(valid_key)
            if entry is None:
                return None
            if entry.expires_at <= self._clock():
                self._items.pop(valid_key, None)
                return None
            return entry.value

    async def set(self, key: str, value: str, *, ttl_s: int) -> None:
        valid_key = _key(key)
        ttl = int(ttl_s)
        if ttl < 1:
            raise ValidationError("cache TTL must be >= 1 second")
        with self._lock:
            self._items[valid_key] = _Entry(
                value=str(value),
                expires_at=self._clock() + ttl,
            )

    async def delete(self, key: str) -> bool:
        valid_key = _key(key)
        with self._lock:
            return self._items.pop(valid_key, None) is not None


def _key(key: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValidationError("cache key must be a non-empty string")
    return key
