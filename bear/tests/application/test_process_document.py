"""Unit: ProcessDocumentUseCase на fake-портах (REQ-B4)."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from bear.application.process_document import (
    NoopAttachmentExtractor,
    ProcessDocumentUseCase,
)
from bear.domain.dto import ProcessRequest
from bear.domain.enums import DocumentStatus, IngestionJobStatus
from bear.domain.errors import (
    ModelUnavailableError,
    NotFoundError,
    ValidationError,
)
from bear.tests.application.fakes import (
    FakeAttachments,
    FakeChunkingFactory,
    FakeChunks,
    FakeConfigs,
    FakeDocuments,
    FakeEmbedding,
    FakeJobs,
    FakeObjects,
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


def _counts(result):
    return (result.document_version, result.chunks_count, result.points_count)


def _build(*, attachments=None, config=None, configs=None, objects=None):
    space = make_space()
    document = make_document(space=space)
    documents = FakeDocuments()
    documents.items[document.id] = document
    storage = FakeStorage()
    storage.items[document.metadata["original_object_key"]] = b"raw document"
    chunks = FakeChunks()
    jobs = FakeJobs()
    job = make_job(document)
    jobs.items[job.id] = job
    parser = FakeParser()
    factory = FakeChunkingFactory()
    embedding = FakeEmbedding()
    sparse = FakeSparse()
    index = FakeVectorIndex()
    service = ProcessDocumentUseCase(
        documents,
        chunks,
        jobs,
        storage,
        parser,
        factory,
        attachments,
        embedding,
        sparse,
        index,
        None,
        FakeSettings(),
        configs=configs,
        config=config if config is not None else make_config(space.id),
        objects=objects,
    )
    request = ProcessRequest(
        document_id=document.id,
        document_version=document.version,
        job_id=job.id,
    )
    return (
        service,
        request,
        documents,
        chunks,
        jobs,
        storage,
        parser,
        factory,
        embedding,
        sparse,
        index,
        job,
        document,
    )


def test_process_happy_path_ready_chunks_and_points() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            documents,
            chunks,
            jobs,
            _,
            parser,
            factory,
            embedding,
            sparse,
            index,
            job,
            document,
        ) = _build(attachments=FakeAttachments())

        result = await service.execute(request, worker_id="worker-1")

        assert result.status is DocumentStatus.READY
        assert result.chunks_count == 2
        assert result.points_count == 2
        assert result.duration_ms >= 0.0

        assert documents.items[document.id].status is DocumentStatus.READY
        assert [item.status for item in documents.updated] == [
            DocumentStatus.PROCESSING,
            DocumentStatus.READY,
        ]

        stored_job = jobs.items[job.id]
        assert stored_job.status is IngestionJobStatus.COMPLETED
        assert stored_job.attempts == 1
        assert stored_job.worker_id == "worker-1"
        assert stored_job.error is None
        assert stored_job.finished_at is not None
        assert jobs.updated_statuses == [
            IngestionJobStatus.PROCESSING,
            IngestionJobStatus.COMPLETED,
        ]

        assert len(chunks.items) == 2
        assert len(chunks.created_batches) == 1
        assert len(index.points) == 2
        assert len(index.upsert_calls) == 1
        assert index.delete_calls[0][1] == document.id
        assert index.delete_calls[0][2] is None
        payload = next(iter(index.points.values())).payload
        assert payload["tenant_id"] == str(document.tenant_id)
        assert payload["space_id"] == str(document.space_id)
        assert payload["config_hash"] == "a" * 64
        assert payload["dense_model_id"] == "dense-test"
        assert payload["block_type"] in {"text", "table"}
        assert parser.calls == 1
        assert factory.calls == 1
        assert embedding.calls == 1
        assert sparse.calls == 1

    asyncio.run(scenario())


def test_process_parser_error_marks_failed_without_index_changes() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            documents,
            chunks,
            jobs,
            _,
            parser,
            _,
            embedding,
            sparse,
            index,
            job,
            document,
        ) = _build()
        parser.error = ValidationError("bad file /tmp/secret.docx")

        with pytest.raises(ValidationError):
            await service.execute(request)

        assert jobs.items[job.id].status is IngestionJobStatus.FAILED
        assert jobs.items[job.id].error == "document is invalid or unsupported"
        assert "secret" not in (jobs.items[job.id].error or "")
        assert documents.items[document.id].status is DocumentStatus.FAILED
        assert chunks.created_batches == []
        assert index.delete_calls == []
        assert index.upsert_calls == []
        assert embedding.calls == 0
        assert sparse.calls == 0

    asyncio.run(scenario())


def test_process_embedding_error_does_not_touch_index_or_chunks() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            _,
            _,
            embedding,
            _sparse,
            index,
            job,
            _document,
        ) = _build()
        embedding.fail = True

        with pytest.raises(ModelUnavailableError):
            await service.execute(request)

        failed = jobs.items[job.id]
        assert failed.status is IngestionJobStatus.FAILED
        assert failed.error == "embedding model is unavailable"
        assert "secret-host" not in (failed.error or "")
        assert "token" not in (failed.error or "")
        assert chunks.created_batches == []
        assert index.delete_calls == []
        assert index.upsert_calls == []

    asyncio.run(scenario())


def test_process_sparse_error_does_not_touch_index_or_chunks() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            _,
            _,
            embedding,
            sparse,
            index,
            job,
            _document,
        ) = _build()
        sparse.fail = True

        with pytest.raises(ModelUnavailableError):
            await service.execute(request)

        assert jobs.items[job.id].status is IngestionJobStatus.FAILED
        assert jobs.items[job.id].error == "embedding model is unavailable"
        assert chunks.created_batches == []
        assert index.delete_calls == []
        assert index.upsert_calls == []
        assert embedding.calls == 1  # dense посчитан раньше sparse, но индекс не тронут

    asyncio.run(scenario())


def test_process_repeated_completed_job_is_idempotent() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            parser,
            factory,
            embedding,
            _sparse,
            index,
            job,
            _document,
        ) = _build()

        first = await service.execute(request)
        second = await service.execute(request)

        assert _counts(second) == _counts(first)
        assert len(index.upsert_calls) == 1
        assert len(chunks.created_batches) == 1
        assert parser.calls == 1
        assert factory.calls == 1
        assert embedding.calls == 1
        assert jobs.items[job.id].status is IngestionJobStatus.COMPLETED

    asyncio.run(scenario())


def test_process_retry_after_failure_reprocesses_without_duplicates() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            documents,
            chunks,
            jobs,
            _,
            _,
            _,
            embedding,
            _sparse,
            index,
            job,
            _document,
        ) = _build()
        embedding.fail = True

        with pytest.raises(ModelUnavailableError):
            await service.execute(request)
        assert jobs.items[job.id].attempts == 1
        assert jobs.items[job.id].status is IngestionJobStatus.FAILED

        embedding.fail = False
        result = await service.execute(request)

        assert result.status is DocumentStatus.READY
        assert jobs.items[job.id].status is IngestionJobStatus.COMPLETED
        assert jobs.items[job.id].attempts == 2
        assert len(chunks.created_batches) == 1
        assert len(index.upsert_calls) == 1
        assert documents.items[request.document_id].status is DocumentStatus.READY

    asyncio.run(scenario())


def test_process_unknown_exception_uses_safe_error_text() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            _chunks,
            jobs,
            _,
            parser,
            _,
            _,
            _,
            _,
            job,
            _document,
        ) = _build()
        parser.error = RuntimeError("token=SECRET text=/tmp/document.docx")

        with pytest.raises(RuntimeError):
            await service.execute(request)

        error = jobs.items[job.id].error or ""
        assert error == "document processing failed"
        assert "SECRET" not in error
        assert "/tmp/" not in error

    asyncio.run(scenario())


def test_process_default_noop_attachments_and_config_repo() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            _,
            _,
            _,
            _,
            index,
            job,
            _document,
        ) = _build(config=None, configs=FakeConfigs(make_config(make_space().id)))
        assert isinstance(service._attachments, NoopAttachmentExtractor)

        result = await service.execute(request)

        assert result.status is DocumentStatus.READY
        assert jobs.items[job.id].status is IngestionJobStatus.COMPLETED
        assert len(chunks.items) == 2
        assert next(iter(index.points.values())).payload["config_hash"] == "a" * 64

    asyncio.run(scenario())


def test_process_attachments_are_persisted_when_extractor_returns_items() -> None:
    async def scenario() -> None:
        from bear.domain.entities import StoredObject

        attachments = FakeAttachments()
        attachments.items = [StoredObject(object_key="attachments/image.png")]
        objects = FakeObjects()
        (
            service,
            request,
            _documents,
            _chunks,
            _jobs,
            _,
            _,
            _,
            _,
            _,
            _index,
            _job,
            document,
        ) = _build(attachments=attachments, objects=objects)

        await service.execute(request)

        assert attachments.calls == 1
        assert len(objects.items) == 1
        stored = next(iter(objects.items.values()))
        assert stored.metadata["kind"] == "attachment"
        assert stored.metadata["document_id"] == str(document.id)

    asyncio.run(scenario())


def test_process_missing_original_marks_failed() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            _chunks,
            jobs,
            storage,
            _parser,
            _factory,
            _embedding,
            _sparse,
            _index,
            job,
            _document,
        ) = _build()
        storage.items.clear()

        with pytest.raises(NotFoundError):
            await service.execute(request)

        assert jobs.items[job.id].status is IngestionJobStatus.FAILED
        assert jobs.items[job.id].error == "required document data is missing"

    asyncio.run(scenario())


def test_process_job_not_found_and_wrong_document() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            _chunks,
            _jobs,
            _,
            _,
            _,
            _,
            _,
            _,
            _job,
            document,
        ) = _build()

        from uuid import uuid4

        with pytest.raises(NotFoundError):
            await service.execute(
                ProcessRequest(document_id=document.id, job_id=uuid4())
            )

        with pytest.raises(ValidationError):
            await service.execute(
                ProcessRequest(document_id=uuid4(), job_id=request.job_id)
            )

    asyncio.run(scenario())


def test_process_vector_upsert_failure_marks_job_failed() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            _,
            _,
            _,
            _,
            index,
            job,
            _document,
        ) = _build()
        index.fail_upsert = True

        from bear.domain.errors import VectorStoreUnavailableError

        with pytest.raises(VectorStoreUnavailableError):
            await service.execute(request)

        assert jobs.items[job.id].status is IngestionJobStatus.FAILED
        assert jobs.items[job.id].error == "vector index is unavailable"
        # Чанки уже записаны; повторный job удалит их и пересоздаст.
        assert len(chunks.created_batches) == 1
        assert len(index.upsert_calls) == 0

    asyncio.run(scenario())


def test_process_chunking_error_does_not_touch_index() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            _,
            factory,
            embedding,
            _,
            index,
            job,
            _document,
        ) = _build()
        factory.error = RuntimeError("chunk failed token=SECRET")

        with pytest.raises(RuntimeError):
            await service.execute(request)

        assert jobs.items[job.id].status is IngestionJobStatus.FAILED
        assert jobs.items[job.id].error == "document processing failed"
        assert chunks.created_batches == []
        assert index.delete_calls == []
        assert index.upsert_calls == []
        assert embedding.calls == 0

    asyncio.run(scenario())


def test_process_request_validation() -> None:
    async def scenario() -> None:
        (service, request, *_rest) = _build()

        with pytest.raises(ValidationError):
            await service.execute("not-a-request")

        with pytest.raises(ValidationError):
            await service.execute(
                ProcessRequest(document_id=request.document_id, job_id=None)
            )

    asyncio.run(scenario())


def test_process_chunk_count_limit() -> None:
    async def scenario() -> None:
        (
            service,
            request,
            _documents,
            chunks,
            jobs,
            _,
            _,
            _,
            _,
            _,
            index,
            job,
            _document,
        ) = _build()
        service._settings = FakeSettings(max_chunks_per_document=1)

        with pytest.raises(ValidationError):
            await service.execute(request)

        assert jobs.items[job.id].status is IngestionJobStatus.FAILED
        assert chunks.created_batches == []
        assert index.delete_calls == []
        assert index.upsert_calls == []

    asyncio.run(scenario())


def test_process_mapping_config_and_parser() -> None:
    async def scenario() -> None:
        (service, request, _documents, _chunks, _jobs, *_rest) = _build()
        parser = FakeParser()
        service._parsers = {".txt": parser}
        service._config = {
            "chunking_config": {"strategy": "recursive"},
            "dense_model_id": "dense-map",
            "sparse_model_id": "sparse-map",
            "config_hash": "b" * 64,
        }

        result = await service.execute(request)

        assert result.status is DocumentStatus.READY
        assert parser.calls == 1
        assert result.points_count == 2

    asyncio.run(scenario())


def test_process_original_from_object_repository() -> None:
    async def scenario() -> None:
        from dataclasses import replace

        from bear.domain.entities import StoredObject

        objects = FakeObjects()
        object_id = uuid4()
        original = StoredObject(
            id=object_id,
            object_key="tenant/repo/original.txt",
            metadata={"kind": "original", "document_id": "x", "document_version": 1},
        )
        objects.items[object_id] = original

        (
            service,
            request,
            documents,
            _chunks,
            _jobs,
            storage,
            *_rest,
        ) = _build(objects=objects)
        document = documents.items[request.document_id]
        documents.items[document.id] = replace(
            document,
            original_object_id=object_id,
            metadata={},
        )
        storage.items.clear()
        storage.items[original.object_key] = b"raw"

        result = await service.execute(request)

        assert result.status is DocumentStatus.READY
        assert documents.items[document.id].status is DocumentStatus.READY

    asyncio.run(scenario())
