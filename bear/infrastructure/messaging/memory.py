"""In-memory ``StreamsPublisher`` для dev/stand и unit-тестов (REQ-B10)."""

from __future__ import annotations

import itertools
import threading

from bear.domain.entities import IngestionJob

__all__ = ["InMemoryStreamsPublisher"]


class InMemoryStreamsPublisher:
    """Поток в памяти: детерминированные id и доступ к опубликованным полям."""

    def __init__(self, stream: str = "ingestion.jobs") -> None:
        self._stream = stream
        self._seq = itertools.count(1)
        self._messages: list[tuple[str, dict[str, str]]] = []
        self._lock = threading.Lock()

    @property
    def stream(self) -> str:
        return self._stream

    @property
    def messages(self) -> tuple[tuple[str, dict[str, str]], ...]:
        with self._lock:
            return tuple((message_id, dict(fields)) for message_id, fields in self._messages)

    async def publish(self, job: IngestionJob) -> str:
        message_id = f"{int(job.priority)}-{next(self._seq)}"
        fields = {
            "job_id": str(job.id),
            "document_id": str(job.document_id),
            "document_version": str(int(job.document_version)),
            "priority": str(int(job.priority)),
            "attempts": str(int(job.attempts)),
        }
        with self._lock:
            self._messages.append((message_id, fields))
        return message_id
