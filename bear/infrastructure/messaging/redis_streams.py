"""Redis Streams publisher (REQ-B10).

Публикует задачу ингестии в ``ingestion.jobs`` (XADD). Поля — только
идентификаторы и статусные числа: секретов, DSN и текста документов в
потоке нет. Worker (S3-T2) читает тот же контракт через XREADGROUP.
"""

from __future__ import annotations

from bear.domain.entities import IngestionJob
from bear.domain.errors import ConfigurationError

__all__ = ["RedisStreamsPublisher"]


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
