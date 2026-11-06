"""Порты worker-а ингестии (REQ-B10).

``JobStream`` — минимальный контракт consumer group; его реализуют
``InMemoryStreamsPublisher`` (dev/тесты) и ``RedisJobStream`` (prod).
``JobClaimer`` — необязательное атомарное расширение репозитория job-ов:
если адаптер его не предоставляет, worker использует optimistic
``get`` + ``update``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from uuid import UUID

from bear.domain.entities import IngestionJob
from bear.infrastructure.messaging.contracts import StreamMessage

__all__ = ["JobClaimer", "JobStream"]


@runtime_checkable
class JobStream(Protocol):
    """Consumer group Redis Streams (XREADGROUP/XACK/XAUTOCLAIM)."""

    async def ensure_group(self) -> None: ...

    async def read_group(
        self,
        *,
        count: int = 10,
        block_ms: int = 0,
    ) -> list[StreamMessage]: ...

    async def ack(self, *message_ids: str) -> int: ...

    async def autoclaim(
        self,
        *,
        min_idle_ms: int,
        count: int = 10,
    ) -> list[StreamMessage]: ...

    async def append(self, fields: dict[str, str]) -> str: ...

    async def append_dlq(self, fields: dict[str, str]) -> str: ...


@runtime_checkable
class JobClaimer(Protocol):
    """Атомарный claim (``UPDATE … WHERE status='QUEUED'`` / SKIP LOCKED)."""

    async def claim(self, job_id: UUID, worker_id: str) -> IngestionJob | None: ...
