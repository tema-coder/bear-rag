"""In-memory ``ObjectStorage`` для dev/stand и unit-тестов (REQ-B9).

Повторяет контракт MinIO-адаптера: те же проверки ключа, TTL presigned URL
и возвращаемая сущность ``StoredObject``. Данные живут в процессе.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from urllib.parse import quote

from bear.domain.entities import StoredObject
from bear.domain.errors import NotFoundError, ValidationError
from bear.infrastructure.storage.keys import validate_object_key

__all__ = ["MAX_PRESIGNED_TTL_S", "InMemoryObjectStorage"]

MAX_PRESIGNED_TTL_S = 900
_STREAM_CHUNK = 64 * 1024


@dataclass(frozen=True, slots=True)
class _Stored:
    data: bytes
    content_type: str
    checksum: str


class InMemoryObjectStorage:
    """Детерминированное объектное хранилище в памяти."""

    def __init__(self, *, bucket: str = "bear") -> None:
        self._bucket = str(bucket)
        self._items: dict[str, _Stored] = {}

    async def put(self, key: str, data: bytes, *, content_type: str) -> StoredObject:
        valid_key = validate_object_key(key)
        payload = bytes(data)
        checksum = hashlib.sha256(payload).hexdigest()
        self._items[valid_key] = _Stored(
            data=payload,
            content_type=str(content_type),
            checksum=checksum,
        )
        return StoredObject(
            object_key=valid_key,
            mime_type=str(content_type),
            size=len(payload),
            checksum=checksum,
        )

    async def get(self, key: str) -> bytes:
        valid_key = validate_object_key(key)
        item = self._items.get(valid_key)
        if item is None:
            raise NotFoundError("object not found")
        return item.data

    async def open_stream(self, key: str):
        valid_key = validate_object_key(key)
        item = self._items.get(valid_key)
        if item is None:
            raise NotFoundError("object not found")
        data = item.data
        for offset in range(0, len(data), _STREAM_CHUNK):
            yield data[offset : offset + _STREAM_CHUNK]
            await asyncio.sleep(0)

    async def delete(self, key: str) -> bool:
        valid_key = validate_object_key(key)
        return self._items.pop(valid_key, None) is not None

    async def presigned_url(self, key: str, *, expires_s: int = 900) -> str:
        valid_key = validate_object_key(key)
        ttl = _validate_ttl(expires_s)
        if valid_key not in self._items:
            raise NotFoundError("object not found")
        return f"memory://{self._bucket}/{quote(valid_key)}?expires={ttl}"

    def __len__(self) -> int:
        return len(self._items)


def _validate_ttl(expires_s: int) -> int:
    ttl = int(expires_s)
    if ttl < 1 or ttl > MAX_PRESIGNED_TTL_S:
        raise ValidationError(
            f"presigned URL TTL must be between 1 and {MAX_PRESIGNED_TTL_S} seconds"
        )
    return ttl
