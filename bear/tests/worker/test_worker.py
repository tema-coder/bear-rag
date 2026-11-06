"""Unit: IngestionWorker на in-memory streams и fake-портах (REQ-B10).

Без Redis и PostgreSQL: consumer group, XACK, XAUTOCLAIM, retry, DLQ,
двойная доставка и graceful shutdown по SIGTERM.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bear.application.process_document import ProcessDocumentUseCase
from bear.composition import build_ingestion_worker, build_services
from bear.domain.enums import DocumentStatus, IngestionJobStatus
from bear.domain.errors import ConfigurationError
from bear.infrastructure.config import BearSettings
from bear.infrastructure.messaging.memory import InMemoryStreamsPublisher
from bear.infrastructure.messaging.redis_streams import RedisJobStream
from bear.tests.application.fakes import (
    FakeChunkingFactory,
    FakeChunks,
    FakeDocuments,
    FakeEmbedding,
    FakeJobs,
    FakeParser,
    FakeSettings,
    FakeSparse,
    FakeStorage,
    FakeVectorIndex,
    make_config,
    make_document,
    make_job,
    make_space,
)
from bear.worker.worker import IngestionWorker


async def _no_sleep(_: float) -> None:
    return None


@dataclass
class _Harness:
    worker: IngestionWorker
    stream: InMemoryStreamsPublisher
    jobs: FakeJobs
    documents: FakeDocuments
    job: object
    document: object
    parser: FakeParser
    index: FakeVectorIndex


def _build_harness(
    *,
    fail_embedding: bool = False,
    max_attempts: int = 2,
    clock=None,
) -> _Harness:
    space = make_space()
    document = make_document(space=space)
    documents = FakeDocuments()
    documents.items[document.id] = document
    storage = FakeStorage()
    storage.items[document.metadata["original_object_key"]] = b"raw document text"
    chunks = FakeChunks()
    jobs = FakeJobs()
    job = make_job(document)
    jobs.items[job.id] = job
    parser = FakeParser()
    factory = FakeChunkingFactory()
    embedding = FakeEmbedding()
    embedding.fail = fail_embedding
    sparse = FakeSparse()
    index = FakeVectorIndex()
    use_case = ProcessDocumentUseCase(
        documents,
        chunks,
        jobs,
        storage,
        parser,
        factory,
        None,
        embedding,
        sparse,
        index,
        None,
        FakeSettings(),
        config=make_config(space.id),
    )
    stream = InMemoryStreamsPublisher(
        stream="ingestion.jobs",
        group="bear-ingestion",
        consumer="worker-1",
        dlq_stream="ingestion.jobs.dlq",
        clock=clock,
    )
    worker = IngestionWorker(
        processor=use_case,
        jobs=jobs,
        documents=documents,
        stream=stream,
        worker_id="worker-1",
        group="bear-ingestion",
        max_attempts=max_attempts,
        retry_backoff_s=0.0,
        claim_idle_ms=1000,
        read_count=10,
        poll_timeout_ms=1,
        sleep=_no_sleep,
    )
    return _Harness(
        worker=worker,
        stream=stream,
        jobs=jobs,
        documents=documents,
        job=job,
        document=document,
        parser=parser,
        index=index,
    )


def test_publish_consume_ack_completes_job() -> None:
    async def scenario() -> None:
        h = _build_harness()
        await h.stream.publish(h.job)
        handled = await h.worker.run_once()

        assert handled == 1
        assert h.jobs.items[h.job.id].status is IngestionJobStatus.COMPLETED
        assert h.jobs.items[h.job.id].attempts == 1
        assert h.documents.items[h.document.id].status is DocumentStatus.READY
        assert h.index.points
        assert h.stream.pending_ids == ()
        assert h.stream.dlq_messages == ()

    asyncio.run(scenario())


def test_failure_retries_then_dlq_and_document_failed() -> None:
    async def scenario() -> None:
        h = _build_harness(fail_embedding=True, max_attempts=2)
        await h.stream.publish(h.job)

        await h.worker.run_once()
        retried = h.jobs.items[h.job.id]
        assert retried.status is IngestionJobStatus.QUEUED
        assert retried.attempts == 1
        assert h.documents.items[h.document.id].status is DocumentStatus.FAILED
        assert len(h.stream.messages) == 2
        assert h.stream.pending_ids == ()

        await h.worker.run_once()
        failed = h.jobs.items[h.job.id]
        assert failed.status is IngestionJobStatus.FAILED
        assert failed.attempts == 2
        assert h.documents.items[h.document.id].status is DocumentStatus.FAILED
        assert h.stream.pending_ids == ()
        assert len(h.stream.dlq_messages) == 1

        _, fields = h.stream.dlq_messages[0]
        assert fields["job_id"] == str(h.job.id)
        assert fields["attempts"] == "2"
        assert fields["error"] == "model_unavailable"
        assert "secret" not in repr(fields).lower()
        assert "raw document" not in repr(fields).lower()

        # Повторная доставка DLQ-сообщения не создаёт дубль.
        await h.stream.append(dict(fields))
        await h.worker.run_once()
        assert len(h.stream.dlq_messages) == 1
        assert h.stream.pending_ids == ()

    asyncio.run(scenario())


def test_duplicate_message_does_not_process_twice() -> None:
    async def scenario() -> None:
        h = _build_harness()
        await h.stream.publish(h.job)
        await h.stream.publish(h.job)

        handled = await h.worker.run_once()

        assert handled == 2
        assert h.parser.calls == 1
        assert len(h.index.upsert_calls) == 1
        assert h.jobs.items[h.job.id].attempts == 1
        assert h.jobs.items[h.job.id].status is IngestionJobStatus.COMPLETED
        assert h.stream.pending_ids == ()

    asyncio.run(scenario())


def test_autoclaim_recovers_stuck_pending_message() -> None:
    async def scenario() -> None:
        now = [1000.0]
        h = _build_harness(clock=lambda: now[0])
        await h.stream.publish(h.job)

        # Первый consumer получил сообщение и умер, не сделав XACK.
        delivered = await h.stream.read_group(count=10)
        assert len(delivered) == 1
        assert h.stream.pending_ids == (delivered[0].id,)

        now[0] += 2.0
        await h.worker.run_once()

        assert h.jobs.items[h.job.id].status is IngestionJobStatus.COMPLETED
        assert h.parser.calls == 1
        assert h.stream.pending_ids == ()

    asyncio.run(scenario())


def test_sigterm_requests_graceful_shutdown() -> None:
    async def scenario() -> None:
        settings = BearSettings(
            profile="stand",
            embedding_mode="local",
            sparse_mode="local",
            rerank_mode="none",
            worker_poll_timeout_ms=1,
        )
        services = await build_services(settings)
        try:
            worker = build_ingestion_worker(services)
            worker.install_signal_handlers()
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                await asyncio.sleep(0.05)
                assert worker.stopping is True
                await asyncio.wait_for(worker.run_forever(), timeout=2.0)
            finally:
                worker.restore_signal_handlers()
        finally:
            await services.aclose()

    asyncio.run(scenario())


def test_processing_job_claimed_by_another_worker_is_not_duplicated() -> None:
    async def scenario() -> None:
        h = _build_harness()
        h.jobs.items[h.job.id] = replace(
            h.job,
            status=IngestionJobStatus.PROCESSING,
            worker_id="another-worker",
            started_at=datetime.now(UTC),
            attempts=1,
        )
        await h.stream.publish(h.job)

        await h.worker.run_once()

        stored = h.jobs.items[h.job.id]
        assert stored.status is IngestionJobStatus.PROCESSING
        assert stored.worker_id == "another-worker"
        assert h.parser.calls == 0
        assert h.stream.pending_ids == ()

    asyncio.run(scenario())


def test_stale_processing_job_is_taken_over_after_autoclaim() -> None:
    async def scenario() -> None:
        h = _build_harness()
        h.jobs.items[h.job.id] = replace(
            h.job,
            status=IngestionJobStatus.PROCESSING,
            worker_id="dead-worker",
            started_at=datetime.now(UTC) - timedelta(hours=1),
            attempts=1,
        )
        await h.stream.publish(h.job)

        await h.worker.run_once()

        stored = h.jobs.items[h.job.id]
        assert stored.status is IngestionJobStatus.COMPLETED
        assert stored.worker_id == "worker-1"
        assert h.parser.calls == 1

    asyncio.run(scenario())


def test_malformed_and_missing_jobs_are_acked() -> None:
    async def scenario() -> None:
        h = _build_harness()
        await h.stream.append({"job_id": "not-a-uuid"})
        await h.stream.append({"job_id": str(uuid4())})

        handled = await h.worker.run_once()

        assert handled == 2
        assert h.stream.pending_ids == ()
        assert h.parser.calls == 0

    asyncio.run(scenario())


def test_run_forever_stops_after_request_shutdown() -> None:
    async def scenario() -> None:
        h = _build_harness()
        task = asyncio.create_task(h.worker.run_forever())
        await asyncio.sleep(0.02)
        h.worker.request_shutdown()
        await asyncio.wait_for(task, timeout=1.0)
        assert h.worker.stopping is True

    asyncio.run(scenario())


def test_worker_logs_do_not_leak_document_or_exception_text(caplog) -> None:
    async def scenario() -> None:
        caplog.set_level(logging.DEBUG)
        h = _build_harness(fail_embedding=True, max_attempts=1)
        await h.stream.publish(h.job)
        await h.worker.run_once()

    asyncio.run(scenario())

    assert "secret-host" not in caplog.text
    assert "raw document" not in caplog.text
    assert "model_unavailable" in caplog.text
    assert "document/versions" not in caplog.text


class _FakeRedis:
    def __init__(self) -> None:
        self.group_calls: list[tuple[str, str, str, bool]] = []
        self.acked: list[tuple[str, str, list[str]]] = []
        self.added: list[tuple[str, dict[str, str]]] = []

    async def xgroup_create(self, stream, group, *, id, mkstream):
        self.group_calls.append((stream, group, id, mkstream))
        return True

    async def xreadgroup(self, group, consumer, streams, *, count, block):
        del group, consumer, streams, count, block
        return {b"ingestion.jobs": [(b"1-1", {b"job_id": b"job-1"})]}

    async def xack(self, stream, group, *message_ids):
        self.acked.append((stream, group, list(message_ids)))
        return len(message_ids)

    async def xautoclaim(self, stream, group, consumer, *, min_idle_time, start_id, count):
        del stream, group, consumer, min_idle_time, start_id, count
        return (b"0-0", [(b"1-1", {b"job_id": b"job-1"})], [])

    async def xadd(self, stream, fields):
        self.added.append((stream, dict(fields)))
        return b"2-1"


def test_redis_job_stream_group_and_decoding() -> None:
    async def scenario() -> None:
        client = _FakeRedis()
        stream = RedisJobStream(
            client,
            stream="ingestion.jobs",
            group="bear-ingestion",
            consumer="worker-1",
            dlq_stream="ingestion.jobs.dlq",
        )
        await stream.ensure_group()
        assert client.group_calls == [
            ("ingestion.jobs", "bear-ingestion", "0", True)
        ]

        messages = await stream.read_group(count=5, block_ms=10)
        assert [message.id for message in messages] == ["1-1"]
        assert messages[0].fields == {"job_id": "job-1"}

        claimed = await stream.autoclaim(min_idle_ms=1000, count=5)
        assert claimed[0].fields["job_id"] == "job-1"

        await stream.ack("1-1")
        assert client.acked == [("ingestion.jobs", "bear-ingestion", ["1-1"])]

        await stream.append_dlq({"job_id": "job-1"})
        assert client.added[0][0] == "ingestion.jobs.dlq"

    asyncio.run(scenario())


def test_composition_builds_worker_with_bear_ingestion_group() -> None:
    async def scenario() -> None:
        settings = BearSettings(
            profile="stand",
            embedding_mode="local",
            sparse_mode="local",
            rerank_mode="none",
        )
        services = await build_services(settings)
        try:
            worker = build_ingestion_worker(services)
            assert worker.group == "bear-ingestion"
            assert worker.worker_id
        finally:
            await services.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("bad_attempts", [0, -1])
def test_worker_rejects_invalid_max_attempts(bad_attempts: int) -> None:
    with pytest.raises(ConfigurationError):
        _build_worker_with(max_attempts=bad_attempts)


def _build_worker_with(max_attempts: int) -> IngestionWorker:
    jobs = FakeJobs()
    stream = InMemoryStreamsPublisher()
    return IngestionWorker(
        processor=SimpleNamespace(execute=_noop_execute),
        jobs=jobs,
        stream=stream,
        worker_id="worker-1",
        max_attempts=max_attempts,
    )


async def _noop_execute(*args, **kwargs):
    return None
