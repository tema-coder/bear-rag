"""In-memory ``StreamsPublisher`` и consumer group для dev/stand и unit-тестов.

Реализует контракт Redis Streams, который нужен worker-у (REQ-B10):

* ``publish``/``append`` — XADD в ``ingestion.jobs``;
* ``read_group`` — XREADGROUP ``>`` с cursor-ом группы;
* ``ack`` — XACK;
* ``autoclaim`` — XAUTOCLAIM зависших (pending) сообщений;
* ``append_dlq`` — XADD в ``ingestion.jobs.dlq``.

Часы инъектируются, поэтому тест может «состарить» pending-сообщение без
реальных задержек. Текст документа и секреты в сообщения не кладутся.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from bear.domain.entities import IngestionJob
from bear.infrastructure.messaging.contracts import StreamMessage

__all__ = ["InMemoryStreamsPublisher"]

DEFAULT_GROUP = "bear-ingestion"
DEFAULT_DLQ_STREAM = "ingestion.jobs.dlq"


@dataclass(slots=True)
class _Pending:
    consumer: str
    delivered_at: float


@dataclass(slots=True)
class _Group:
    last_index: int = 0
    pending: dict[str, _Pending] | None = None

    def __post_init__(self) -> None:
        if self.pending is None:
            self.pending = {}


class InMemoryStreamsPublisher:
    """Поток в памяти: XADD, consumer group, XACK и XAUTOCLAIM."""

    def __init__(
        self,
        stream: str = "ingestion.jobs",
        *,
        group: str = DEFAULT_GROUP,
        consumer: str = "worker-1",
        dlq_stream: str = DEFAULT_DLQ_STREAM,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._stream = stream
        self._dlq_stream = dlq_stream
        self._group_name = group
        self._consumer = consumer
        self._clock = clock or time.monotonic
        self._seq = itertools.count(1)
        self._messages: list[StreamMessage] = []
        self._dlq_messages: list[StreamMessage] = []
        self._index: dict[str, int] = {}
        self._groups: dict[str, _Group] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Свойства для тестов и наблюдаемости
    # ------------------------------------------------------------------

    @property
    def stream(self) -> str:
        return self._stream

    @property
    def dlq_stream(self) -> str:
        return self._dlq_stream

    @property
    def group(self) -> str:
        return self._group_name

    @property
    def messages(self) -> tuple[tuple[str, dict[str, str]], ...]:
        with self._lock:
            return tuple(
                (message.id, dict(message.fields)) for message in self._messages
            )

    @property
    def dlq_messages(self) -> tuple[tuple[str, dict[str, str]], ...]:
        with self._lock:
            return tuple(
                (message.id, dict(message.fields)) for message in self._dlq_messages
            )

    @property
    def pending_ids(self) -> tuple[str, ...]:
        with self._lock:
            group = self._groups.get(self._group_name)
            if group is None or group.pending is None:
                return ()
            return tuple(group.pending)

    # ------------------------------------------------------------------
    # Publisher (REQ-B10)
    # ------------------------------------------------------------------

    async def publish(self, job: IngestionJob) -> str:
        return await self.append(
            {
                "job_id": str(job.id),
                "document_id": str(job.document_id),
                "document_version": str(int(job.document_version)),
                "priority": str(int(job.priority)),
                "attempts": str(int(job.attempts)),
            }
        )

    # ------------------------------------------------------------------
    # Stream writer
    # ------------------------------------------------------------------

    async def append(self, fields: Mapping[str, str]) -> str:
        return await self._append(self._messages, self._index, fields)

    async def append_dlq(self, fields: Mapping[str, str]) -> str:
        return await self._append(self._dlq_messages, None, fields)

    async def _append(
        self,
        target: list[StreamMessage],
        index: dict[str, int] | None,
        fields: Mapping[str, str],
    ) -> str:
        with self._lock:
            message_id = f"{int(self._clock() * 1000)}-{next(self._seq)}"
            message = StreamMessage(message_id, dict(fields))
            target.append(message)
            if index is not None:
                index[message_id] = len(target) - 1
            return message_id

    # ------------------------------------------------------------------
    # Consumer group (XREADGROUP / XACK / XAUTOCLAIM)
    # ------------------------------------------------------------------

    async def ensure_group(self) -> None:
        with self._lock:
            self._groups.setdefault(self._group_name, _Group())

    async def read_group(
        self,
        *,
        count: int = 10,
        block_ms: int = 0,
    ) -> list[StreamMessage]:
        del block_ms  # in-memory: без ожидания, пустой результат = poll
        with self._lock:
            group = self._groups.setdefault(self._group_name, _Group())
            if group.pending is None:  # pragma: no cover - защита dataclass
                group.pending = {}
            start = group.last_index
            batch = self._messages[start : start + max(0, int(count))]
            group.last_index = start + len(batch)
            now = self._clock()
            for message in batch:
                group.pending[message.id] = _Pending(
                    consumer=self._consumer,
                    delivered_at=now,
                )
            return [StreamMessage(message.id, dict(message.fields)) for message in batch]

    async def ack(self, *message_ids: str) -> int:
        with self._lock:
            group = self._groups.get(self._group_name)
            if group is None or group.pending is None:
                return 0
            removed = 0
            for message_id in message_ids:
                if group.pending.pop(str(message_id), None) is not None:
                    removed += 1
            return removed

    async def autoclaim(
        self,
        *,
        min_idle_ms: int,
        count: int = 10,
    ) -> list[StreamMessage]:
        threshold_s = max(0, int(min_idle_ms)) / 1000.0
        now = self._clock()
        claimed: list[StreamMessage] = []
        with self._lock:
            group = self._groups.get(self._group_name)
            if group is None or group.pending is None:
                return []
            for message_id, pending in group.pending.items():
                if len(claimed) >= max(0, int(count)):
                    break
                if now - pending.delivered_at < threshold_s:
                    continue
                index = self._index.get(message_id)
                if index is None:  # pragma: no cover - защита от рассогласования
                    continue
                message = self._messages[index]
                claimed.append(StreamMessage(message.id, dict(message.fields)))
                group.pending[message_id] = _Pending(
                    consumer=self._consumer,
                    delivered_at=now,
                )
            return claimed
