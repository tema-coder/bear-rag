"""Unit: UploadDocumentService на fake-портах (REQ-B3/B16)."""

from __future__ import annotations

import asyncio
import hashlib

import pytest

from bear.application.upload_document import UploadDocumentService
from bear.domain.dto import UploadRequest
from bear.domain.enums import DocumentStatus, IngestionJobStatus
from bear.domain.errors import (
    NotFoundError,
    ObjectStorageUnavailableError,
    PermissionDeniedError,
    ValidationError,
)
from bear.tests.application.fakes import (
    FakeAuthorization,
    FakeCache,
    FakeDocuments,
    FakeJobs,
    FakeObjects,
    FakePublisher,
    FakeSettings,
    FakeSpaces,
    FakeStorage,
    make_space,
    make_user,
)

DATA = b"hello world"


def _service(
    *,
    settings: FakeSettings | None = None,
    objects: FakeObjects | None = None,
    cache: FakeCache | None = None,
):
    documents = FakeDocuments()
    jobs = FakeJobs()
    storage = FakeStorage()
    spaces = FakeSpaces()
    space = make_space()
    spaces.items[space.id] = space
    authorization = FakeAuthorization()
    publisher = FakePublisher()
    service = UploadDocumentService(
        documents,
        jobs,
        storage,
        spaces,
        authorization,
        publisher,
        settings or FakeSettings(),
        objects=objects,
        cache=cache,
    )
    return service, documents, jobs, storage, spaces, authorization, publisher, space


def _request(space_id, *, filename="doc.txt", mime="text/plain", size=None, checksum=None):
    return UploadRequest(
        space_id=space_id,
        filename=filename,
        mime_type=mime,
        size=len(DATA) if size is None else size,
        checksum=checksum,
    )


def test_upload_happy_path_creates_document_object_and_job() -> None:
    async def scenario() -> None:
        objects = FakeObjects()
        service, docs, jobs, storage, _, _, publisher, space = _service(objects=objects)
        user = make_user()

        result = await service.execute(user, _request(space.id), DATA)

        assert result.status is DocumentStatus.UPLOADED
        assert result.document_id == docs.created[0].id
        assert docs.created[0].status is DocumentStatus.UPLOADING
        stored = docs.items[result.document_id]
        assert stored.status is DocumentStatus.UPLOADED
        assert stored.owner_id == user.id
        assert stored.tenant_id == space.tenant_id
        assert stored.size == len(DATA)
        assert stored.checksum == hashlib.sha256(DATA).hexdigest()
        assert stored.original_object_id is not None

        key = storage.put_calls[0][0]
        assert key.startswith(
            f"tenant/{space.tenant_id}/spaces/{space.id}/documents/"
            f"{result.document_id}/versions/1/original/"
        )
        assert storage.put_calls[0][1] == "text/plain"

        original = objects.items[stored.original_object_id]
        assert original.metadata["kind"] == "original"
        assert original.metadata["document_id"] == str(result.document_id)

        job = jobs.items[result.job_id]
        assert job.status is IngestionJobStatus.QUEUED
        assert job.document_id == result.document_id
        assert job.attempts == 0
        assert [item.id for item in publisher.published] == [result.job_id]

    asyncio.run(scenario())


def test_upload_storage_failure_compensates_document() -> None:
    async def scenario() -> None:
        service, docs, jobs, storage, _, _, publisher, space = _service()
        storage.fail_put = True

        with pytest.raises(ObjectStorageUnavailableError):
            await service.execute(make_user(), _request(space.id), DATA)

        assert len(docs.created) == 1
        document_id = docs.created[0].id
        assert await docs.get(document_id) is None
        assert document_id in docs.deleted
        assert jobs.items == {}
        assert publisher.published == []
        assert storage.items == {}

    asyncio.run(scenario())


def test_upload_publish_failure_compensates_document_and_object() -> None:
    async def scenario() -> None:
        service, docs, jobs, storage, _, _, publisher, space = _service()
        publisher.fail = True

        with pytest.raises(RuntimeError):
            await service.execute(make_user(), _request(space.id), DATA)

        document_id = docs.created[0].id
        assert await docs.get(document_id) is None
        assert len(storage.delete_calls) == 1
        assert storage.items == {}
        # job успел создаться, но документ скрыт и не остаётся UPLOADING.
        assert len(jobs.items) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("filename", "mime", "data", "size", "checksum", "max_bytes"),
    [
        ("doc.exe", "application/octet-stream", DATA, len(DATA), None, 10_000),
        ("doc.txt", "image/gif", DATA, len(DATA), None, 10_000),
        ("doc.txt", "text/plain", b"", 0, None, 10_000),
        ("doc.txt", "text/plain", DATA, len(DATA) - 1, None, 10_000),
        ("doc.txt", "text/plain", DATA, len(DATA), "0" * 64, 10_000),
        ("../doc.txt", "text/plain", DATA, len(DATA), None, 10_000),
        ("doc.txt", "text/plain", b"12345", 5, None, 4),
    ],
)
def test_upload_validation_rejects_bad_request(
    filename,
    mime,
    data,
    size,
    checksum,
    max_bytes,
) -> None:
    async def scenario() -> None:
        service, docs, jobs, _, _, _, publisher, space = _service(
            settings=FakeSettings(max_upload_bytes=max_bytes)
        )
        with pytest.raises(ValidationError):
            await service.execute(
                make_user(),
                _request(
                    space.id,
                    filename=filename,
                    mime=mime,
                    size=size,
                    checksum=checksum,
                ),
                data,
            )
        assert docs.created == []
        assert jobs.items == {}
        assert publisher.published == []

    asyncio.run(scenario())


def test_upload_idempotency_key_returns_same_document_and_job() -> None:
    async def scenario() -> None:
        cache = FakeCache()
        service, docs, jobs, _, _, _, publisher, space = _service(cache=cache)
        user = make_user()
        request = _request(space.id)

        first = await service.execute(
            user, request, DATA, idempotency_key="idem-1"
        )
        second = await service.execute(
            user, request, DATA, idempotency_key="idem-1"
        )

        assert second.document_id == first.document_id
        assert second.job_id == first.job_id
        assert len(docs.created) == 1
        assert len(jobs.items) == 1
        assert len(publisher.published) == 1
        assert all(ttl > 0 for ttl in cache.ttls.values())

        other_data = b"another document"
        third = await service.execute(
            user,
            _request(space.id, size=len(other_data)),
            other_data,
            idempotency_key="idem-2",
        )
        assert third.document_id != first.document_id
        assert len(docs.created) == 2

    asyncio.run(scenario())


def test_upload_denied_by_acl_does_not_create_document() -> None:
    async def scenario() -> None:
        service, docs, _, _, _, authorization, _, space = _service()
        authorization.upload = False

        with pytest.raises(PermissionDeniedError):
            await service.execute(make_user(), _request(space.id), DATA)

        assert docs.created == []

    asyncio.run(scenario())


def test_upload_unknown_space_fails() -> None:
    async def scenario() -> None:
        service, docs, _, _, spaces, _, _, _ = _service()
        unknown_space = make_space()
        # Пространство не добавлено в FakeSpaces.
        with pytest.raises(NotFoundError):
            await service.execute(
                make_user(),
                _request(unknown_space.id),
                DATA,
            )
        assert docs.created == []
        assert unknown_space.id not in spaces.items

    asyncio.run(scenario())
