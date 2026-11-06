"""IngestionWorker: consumer group, retries, DLQ и graceful shutdown (REQ-B10).

Поток одного job-а:

``QUEUED`` → claim в PostgreSQL/памяти → ``PROCESSING`` →
``ProcessDocumentUseCase`` → ``COMPLETED`` (XACK).

Ошибка обработки оставляет job в ``FAILED`` (это делает use case) и:

* при ``attempts < max_attempts`` job возвращается в ``QUEUED``, в stream
  публикуется retry-сообщение, исходное сообщение подтверждается XACK;
* после лимита попыток job остаётся ``FAILED``, документ переводится в
  ``FAILED``, сообщение уходит в ``ingestion.jobs.dlq``.

Повторная доставка того же job-а не запускает обработку дважды: статус
``COMPLETED``/``PROCESSING`` и атомарный claim отсекают дубли. Логируются
только id, статусы и коды ошибок — без текста документа, query и секретов.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID

from bear.domain.dto import ProcessRequest
from bear.domain.entities import IngestionJob
from bear.domain.enums import DocumentStatus, IngestionJobStatus
from bear.domain.errors import ConfigurationError
from bear.infrastructure.messaging.contracts import StreamMessage
from bear.worker.ports import JobStream

__all__ = ["DEFAULT_CONSUMER_GROUP", "IngestionWorker"]

DEFAULT_CONSUMER_GROUP = "bear-ingestion"
_DEFAULT_READ_COUNT = 10
_DEFAULT_CLAIM_IDLE_MS = 30_000
_DEFAULT_MAX_ATTEMPTS = 3
_DEFAULT_BACKOFF_S = 1.0
_DEFAULT_MAX_BACKOFF_S = 30.0
_DEFAULT_POLL_TIMEOUT_MS = 1_000


def _utcnow() -> datetime:
    return datetime.now(UTC)


class IngestionWorker:
    """Читает job-ы из consumer group и прогоняет ``ProcessDocumentUseCase``."""

    def __init__(
        self,
        *,
        processor,
        jobs,
        stream: JobStream,
        documents=None,
        worker_id: str,
        group: str = DEFAULT_CONSUMER_GROUP,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        retry_backoff_s: float = _DEFAULT_BACKOFF_S,
        max_backoff_s: float = _DEFAULT_MAX_BACKOFF_S,
        claim_idle_ms: int = _DEFAULT_CLAIM_IDLE_MS,
        read_count: int = _DEFAULT_READ_COUNT,
        poll_timeout_ms: int = _DEFAULT_POLL_TIMEOUT_MS,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not worker_id or not str(worker_id).strip():
            raise ConfigurationError("worker_id must be a non-empty string")
        if int(max_attempts) < 1:
            raise ConfigurationError("max_attempts must be >= 1")
        if float(retry_backoff_s) < 0:
            raise ConfigurationError("retry_backoff_s must be non-negative")
        if int(claim_idle_ms) < 0:
            raise ConfigurationError("claim_idle_ms must be non-negative")
        self._processor = processor
        self._jobs = jobs
        self._documents = documents
        self._stream = stream
        self._worker_id = str(worker_id)
        self._group = group
        self._max_attempts = int(max_attempts)
        self._retry_backoff_s = float(retry_backoff_s)
        self._max_backoff_s = float(max_backoff_s)
        self._claim_idle_ms = int(claim_idle_ms)
        self._read_count = max(1, int(read_count))
        self._poll_timeout_ms = max(1, int(poll_timeout_ms))
        self._sleep = sleep or asyncio.sleep
        self._logger = logger or logging.getLogger(__name__)
        self._stop = asyncio.Event()
        self._restore_signals: list[signal.Signals] = []

    # ------------------------------------------------------------------
    # Жизненный цикл
    # ------------------------------------------------------------------

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def group(self) -> str:
        return self._group

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def request_shutdown(self) -> None:
        """Идемпотентно просит worker завершиться после текущего job-а."""

        self._stop.set()

    def install_signal_handlers(self) -> None:
        """SIGTERM/SIGINT → graceful shutdown (без ``sys.exit`` из handler-а)."""

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.request_shutdown)
            except (NotImplementedError, RuntimeError):  # pragma: no cover - не main thread
                signal.signal(sig, lambda *_: self.request_shutdown())
            self._restore_signals.append(sig)

    def restore_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in self._restore_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError):  # pragma: no cover
                pass
        self._restore_signals.clear()

    async def run_forever(self) -> None:
        """Крутит poll-цикл до SIGTERM/``request_shutdown``."""

        await self._stream.ensure_group()
        self._logger.info(
            "ingestion worker %s started (group=%s)",
            self._worker_id,
            self._group,
        )
        try:
            while not self._stop.is_set():
                handled = await self.run_once()
                if handled == 0 and not self._stop.is_set():
                    await self._sleep(self._poll_timeout_ms / 1000.0)
                # Гарантируем fairness даже при кастомном no-op sleep.
                await asyncio.sleep(0)
        finally:
            self._logger.info("ingestion worker %s stopped", self._worker_id)

    async def run_once(self) -> int:
        """Один цикл: XAUTOCLAIM зависших, затем XREADGROUP новых."""

        await self._stream.ensure_group()
        messages: list[StreamMessage] = []
        if self._claim_idle_ms > 0:
            messages.extend(
                await self._stream.autoclaim(
                    min_idle_ms=self._claim_idle_ms,
                    count=self._read_count,
                )
            )
        messages.extend(
            await self._stream.read_group(
                count=self._read_count,
                block_ms=self._poll_timeout_ms,
            )
        )

        handled = 0
        seen: set[str] = set()
        for message in messages:
            if message.id in seen:
                continue
            seen.add(message.id)
            if self._stop.is_set() and handled > 0:
                break
            await self._handle_message(message)
            handled += 1
        return handled

    # ------------------------------------------------------------------
    # Обработка одного сообщения
    # ------------------------------------------------------------------

    async def _handle_message(self, message: StreamMessage) -> None:
        job_id = _parse_uuid(message.fields.get("job_id"))
        if job_id is None:
            self._logger.warning(
                "worker %s: skip malformed message %s",
                self._worker_id,
                message.id,
            )
            await self._ack(message.id)
            return

        job = await self._jobs.get(job_id)
        if job is None:
            self._logger.info(
                "worker %s: job %s is missing; ack",
                self._worker_id,
                job_id,
            )
            await self._ack(message.id)
            return

        if job.status is IngestionJobStatus.COMPLETED:
            self._logger.info(
                "worker %s: job %s already completed; ack",
                self._worker_id,
                job_id,
            )
            await self._ack(message.id)
            return

        if bool(job.metadata.get("dlq")):
            self._logger.info(
                "worker %s: job %s already in dlq; ack",
                self._worker_id,
                job_id,
            )
            await self._ack(message.id)
            return

        if (
            job.status is IngestionJobStatus.FAILED
            and int(job.attempts) >= self._max_attempts
        ):
            await self._dead_letter(job, error=job.error or "retry_exhausted")
            await self._ack(message.id)
            return

        claimed = await self._claim(job)
        if claimed is None:
            self._logger.info(
                "worker %s: job %s is claimed by another worker; ack",
                self._worker_id,
                job_id,
            )
            await self._ack(message.id)
            return

        try:
            result = await self._processor.execute(
                ProcessRequest(
                    document_id=claimed.document_id,
                    document_version=int(claimed.document_version),
                    job_id=claimed.id,
                ),
                worker_id=self._worker_id,
            )
        except Exception as exc:  # noqa: BLE001 - любая ошибка job-а → retry/DLQ
            await self._on_failure(claimed, exc)
        else:
            self._logger.info(
                "worker %s: job %s completed (chunks=%s, points=%s)",
                self._worker_id,
                claimed.id,
                getattr(result, "chunks_count", 0),
                getattr(result, "points_count", 0),
            )
        await self._ack(message.id)

    async def _ack(self, message_id: str) -> None:
        try:
            await self._stream.ack(message_id)
        except Exception:  # noqa: BLE001 - redelivery безопаснее падения worker-а
            self._logger.warning(
                "worker %s: failed to ack message %s",
                self._worker_id,
                message_id,
            )

    # ------------------------------------------------------------------
    # Claim
    # ------------------------------------------------------------------

    async def _claim(self, job: IngestionJob) -> IngestionJob | None:
        current = await self._jobs.get(job.id)
        if current is None or current.status is IngestionJobStatus.COMPLETED:
            return None

        if current.status is IngestionJobStatus.FAILED:
            if int(current.attempts) >= self._max_attempts:
                return None
            current = await self._jobs.update(
                replace(
                    current,
                    status=IngestionJobStatus.QUEUED,
                    finished_at=None,
                    worker_id=None,
                )
            )

        if current.status is IngestionJobStatus.PROCESSING:
            # Зависший job после XAUTOCLAIM: забираем только если он старше
            # claim_idle_ms. Живой PROCESSING другого worker-а не трогаем.
            if not self._is_stale(current):
                return None
            return await self._jobs.update(
                replace(
                    current,
                    status=IngestionJobStatus.PROCESSING,
                    worker_id=self._worker_id,
                    started_at=current.started_at or _utcnow(),
                )
            )

        if current.status is not IngestionJobStatus.QUEUED:
            return None

        claim = getattr(self._jobs, "claim", None)
        if callable(claim):
            return await claim(current.id, self._worker_id)

        return await self._jobs.update(
            replace(
                current,
                status=IngestionJobStatus.PROCESSING,
                worker_id=self._worker_id,
                started_at=current.started_at or _utcnow(),
            )
        )

    def _is_stale(self, job: IngestionJob) -> bool:
        if self._claim_idle_ms <= 0:
            return True
        if job.started_at is None:
            return True
        started = job.started_at
        if started.tzinfo is None:
            started = started.replace(tzinfo=UTC)
        age_ms = (_utcnow() - started).total_seconds() * 1000.0
        return age_ms >= self._claim_idle_ms

    # ------------------------------------------------------------------
    # Ошибки, retry и DLQ
    # ------------------------------------------------------------------

    async def _on_failure(self, claimed: IngestionJob, exc: BaseException) -> None:
        error_code = _error_code(exc)
        job = await self._jobs.get(claimed.id) or claimed
        attempts = int(job.attempts)
        # Use case обычно уже увеличил attempts; если упал до этого —
        # фиксируем попытку сами, чтобы retry не был бесконечным.
        if attempts <= int(claimed.attempts):
            attempts = int(claimed.attempts) + 1
            job = replace(job, attempts=attempts)

        if attempts < self._max_attempts:
            delay = self._backoff_delay(attempts)
            if delay > 0:
                await self._sleep(delay)
            requeued = replace(
                job,
                status=IngestionJobStatus.QUEUED,
                finished_at=None,
                worker_id=None,
            )
            await self._jobs.update(requeued)
            await self._stream.append(_job_fields(requeued))
            self._logger.warning(
                "worker %s: job %s failed (error=%s); retry %s/%s",
                self._worker_id,
                requeued.id,
                error_code,
                attempts,
                self._max_attempts,
            )
            return

        failed = replace(
            job,
            status=IngestionJobStatus.FAILED,
            finished_at=job.finished_at or _utcnow(),
            error=job.error or error_code,
        )
        await self._jobs.update(failed)
        await self._mark_document_failed(claimed.document_id)
        await self._dead_letter(failed, error=error_code)
        self._logger.error(
            "worker %s: job %s failed (error=%s); moved to dlq after %s attempts",
            self._worker_id,
            failed.id,
            error_code,
            attempts,
        )

    def _backoff_delay(self, attempts: int) -> float:
        if self._retry_backoff_s <= 0:
            return 0.0
        delay = self._retry_backoff_s * (2 ** max(0, int(attempts) - 1))
        return min(delay, self._max_backoff_s)

    async def _dead_letter(self, job: IngestionJob, *, error: str) -> None:
        if bool(job.metadata.get("dlq")):
            return
        fields = {
            **_job_fields(job),
            "error": str(error),
            "failed_at": _utcnow().isoformat(),
        }
        await self._stream.append_dlq(fields)
        marked = replace(
            job,
            metadata={**dict(job.metadata), "dlq": True},
        )
        await self._jobs.update(marked)
        await self._mark_document_failed(job.document_id)

    async def _mark_document_failed(self, document_id: UUID) -> None:
        if self._documents is None:
            return
        try:
            document = await self._documents.get(document_id)
            if document is None or document.status is DocumentStatus.FAILED:
                return
            await self._documents.update(
                replace(document, status=DocumentStatus.FAILED)
            )
        except Exception:  # noqa: BLE001 - исходная ошибка job-а важнее
            self._logger.warning(
                "worker %s: cannot mark document %s failed",
                self._worker_id,
                document_id,
            )

    # ------------------------------------------------------------------
    # Помощники
    # ------------------------------------------------------------------


def _job_fields(job: IngestionJob) -> dict[str, str]:
    """Поля потока: только идентификаторы и числа, без текста/секретов."""

    return {
        "job_id": str(job.id),
        "document_id": str(job.document_id),
        "document_version": str(int(job.document_version)),
        "priority": str(int(job.priority)),
        "attempts": str(int(job.attempts)),
    }


def _parse_uuid(value: str | None) -> UUID | None:
    if not value:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


def _error_code(exc: BaseException) -> str:
    """Безопасный код ошибки: без текста исключения, URL и секретов."""

    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        return code
    return type(exc).__name__
