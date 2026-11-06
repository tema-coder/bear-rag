"""Redis Streams publisher и consumer group (REQ-B10).

Публикует задачу ингестии в ``ingestion.jobs`` (XADD). Поля — только
идентификаторы и статусные числа: секретов, DSN и текста документов в
потоке нет. Worker читает тот же контракт через XREADGROUP/XACK и
перехватывает зависшие сообщения через XAUTOCLAIM.

``RedisJobStream`` — адаптер для worker-а; ``RedisStreamsPublisher`` —
узкий публикатор для upload-пути.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from bear.domain.entities import IngestionJob
from bear.domain.errors import ConfigurationError
from bear.infrastructure.messaging.contracts import StreamMessage

__all__ = ["RedisJobStream", "RedisStreamsPublisher"]

DEFAULT_GROUP = "bear-ingestion"
DEFAULT_DLQ_STREAM = "ingestion.jobs.dlq"


class RedisStreamsPublisher:
    """``StreamsPublisher`` поверх ``redis.asyncio.Redis``."""

    def __init__(self, client, stream: str = "ingestion.jobs") -> None:
        if not isinstance(stream, str) or not stream.strip():
            raise ConfigurationError("Redis stream name must be a non-empty string")
        self._client = client
        self._stream = stream

    @property
    def stream(self) -> str:
        return self._stream

    async def publish(self, job: IngestionJob) -> str:
        fields = {
            "job_id": str(job.id),
            "document_id": str(job.document_id),
            "document_version": str(int(job.document_version)),
            "priority": str(int(job.priority)),
            "attempts": str(int(job.attempts)),
        }
        message_id = await self._client.xadd(self._stream, fields)
        if isinstance(message_id, bytes):
            return message_id.decode("utf-8", errors="replace")
        return str(message_id)


class RedisJobStream:
    """Consumer group Redis Streams для ingestion-worker-а."""

    def __init__(
        self,
        client,
        *,
        stream: str = "ingestion.jobs",
        group: str = DEFAULT_GROUP,
        consumer: str = "worker-1",
        dlq_stream: str = DEFAULT_DLQ_STREAM,
    ) -> None:
        if not isinstance(stream, str) or not stream.strip():
            raise ConfigurationError("Redis stream name must be a non-empty string")
        if not isinstance(group, str) or not group.strip():
            raise ConfigurationError("Redis consumer group must be a non-empty string")
        self._client = client
        self._stream = stream
        self._group = group
        self._consumer = consumer
        self._dlq_stream = dlq_stream

    @property
    def stream(self) -> str:
        return self._stream

    @property
    def group(self) -> str:
        return self._group

    @property
    def dlq_stream(self) -> str:
        return self._dlq_stream

    async def ensure_group(self) -> None:
        try:
            await self._client.xgroup_create(
                self._stream,
                self._group,
                id="0",
                mkstream=True,
            )
        except Exception as exc:  # BUSYGROUP идемпотентен
            if "BUSYGROUP" not in str(exc):
                raise

    async def read_group(
        self,
        *,
        count: int = 10,
        block_ms: int = 0,
    ) -> list[StreamMessage]:
        raw = await self._client.xreadgroup(
            self._group,
            self._consumer,
            {self._stream: ">"},
            count=max(1, int(count)),
            block=int(block_ms) if int(block_ms) > 0 else None,
        )
        return _convert_messages(raw)

    async def ack(self, *message_ids: str) -> int:
        if not message_ids:
            return 0
        result = await self._client.xack(self._stream, self._group, *message_ids)
        return int(result or 0)

    async def autoclaim(
        self,
        *,
        min_idle_ms: int,
        count: int = 10,
    ) -> list[StreamMessage]:
        raw = await self._client.xautoclaim(
            self._stream,
            self._group,
            self._consumer,
            min_idle_time=max(0, int(min_idle_ms)),
            start_id="0-0",
            count=max(1, int(count)),
        )
        # redis-py: (next_id, messages) на Redis < 7 и
        # (next_id, messages, deleted_ids) на Redis >= 7.
        messages = raw[1] if isinstance(raw, (tuple, list)) and len(raw) > 1 else raw
        return _convert_messages(messages)

    async def append(self, fields: Mapping[str, str]) -> str:
        return await self._xadd(self._stream, fields)

    async def append_dlq(self, fields: Mapping[str, str]) -> str:
        return await self._xadd(self._dlq_stream, fields)

    async def _xadd(self, stream: str, fields: Mapping[str, str]) -> str:
        message_id = await self._client.xadd(stream, dict(fields))
        if isinstance(message_id, bytes):
            return message_id.decode("utf-8", errors="replace")
        return str(message_id)


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _convert_messages(raw: Any) -> list[StreamMessage]:
    """Нормализует ответы xreadgroup/xautoclaim в ``StreamMessage``."""

    if not raw:
        return []
    result: list[StreamMessage] = []
    # xreadgroup: {stream: [(id, fields), ...]}
    batches: Any
    if isinstance(raw, Mapping):
        batches = raw.values()
    else:
        batches = [raw]
    for batch in batches:
        if isinstance(batch, Mapping):  # pragma: no cover - защита формы ответа
            batch = [batch]
        for item in batch or ():
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                continue
            message_id, fields = item[0], item[1]
            if not isinstance(fields, Mapping):
                continue
            result.append(
                StreamMessage(
                    _decode(message_id),
                    {_decode(key): _decode(value) for key, value in fields.items()},
                )
            )
    return result
