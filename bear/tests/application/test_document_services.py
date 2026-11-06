"""Unit: get/delete/get_original use cases на fake-портах (REQ-B6/B17)."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from bear.application.delete_document import DeleteDocumentService
from bear.application.get_document import GetDocumentService
from bear.application.get_original import GetOriginalDocumentService
from bear.domain.entities import Chunk, SparseVector, StoredObject, VectorPoint
from bear.domain.errors import (
    NotFoundError,
    PermissionDeniedError,
    ValidationError,
)
from bear.tests.application.fakes import (
    FakeAuthorization,
    FakeChunks,
    FakeDocuments,
    FakeObjects,
    FakeSettings,
    FakeStorage,
    FakeVectorIndex,
    make_document,
    make_space,
    make_user,
)


def _index_point(document) -> VectorPoint:
    return VectorPoint(
        id=uuid4(),
        dense=(1.0, 0.0),
        sparse=SparseVector(indices=(1,), values=(1.0,)),
        payload={
            "document_id": str(document.id),
            "document_version": int(document.version),
        },
    )


def test_get_document_returns_visible_document() -> None:
    async def scenario() -> None:
        documents = FakeDocuments()
        document = make_document(space=make_space())
        documents.items[document.id] = document
        auth = FakeAuthorization()
        service = GetDocumentService(documents, auth)

        assert await service.execute(make_user(), document.id) == document

        auth.read = False
        with pytest.raises(PermissionDeniedError):
            await service.execute(make_user(), document.id)

        auth.read = True
        with pytest.raises(NotFoundError):
            await service.execute(make_user(), uuid4())

    asyncio.run(scenario())


def test_delete_document_removes_vectors_objects_chunks_and_hides_it() -> None:
    async def scenario() -> None:
        space = make_space()
        document = make_document(space=space)
        documents = FakeDocuments()
        documents.items[document.id] = document
        objects = FakeObjects()
        original = StoredObject(
            object_key=document.metadata["original_object_key"],
            metadata={
                "document_id": str(document.id),
                "document_version": 1,
                "kind": "original",
            },
        )
        objects.items[original.id] = original
        storage = FakeStorage()
        storage.items[original.object_key] = b"data"
        chunks = FakeChunks()
        chunk = Chunk(document_id=document.id, sequence=0, text="text")
        chunks.items[chunk.id] = chunk
        index = FakeVectorIndex()
        index.points[str(_index_point(document).id)] = _index_point(document)
        auth = FakeAuthorization()
        service = DeleteDocumentService(
            documents, chunks, index, storage, auth, objects=objects
        )

        result = await service.execute(make_user(), document.id)

        assert result.deleted is True
        assert result.vectors_deleted == 1
        assert result.objects_deleted == 1
        assert result.chunks_deleted == 1
        assert await documents.get(document.id) is None
        assert await documents.list_by_space(
            document.tenant_id, document.space_id, limit=10, offset=0
        ) == []
        assert storage.items == {}
        assert objects.items == {}
        assert chunks.items == {}

        # Повторный DELETE идемпотентен и не трогает хранилища.
        delete_calls = len(index.delete_calls)
        repeated = await service.execute(make_user(), document.id)
        assert repeated.deleted is False
        assert len(index.delete_calls) == delete_calls

    asyncio.run(scenario())


def test_delete_document_denied_by_acl() -> None:
    async def scenario() -> None:
        documents = FakeDocuments()
        document = make_document(space=make_space())
        documents.items[document.id] = document
        storage = FakeStorage()
        storage.items[document.metadata["original_object_key"]] = b"data"
        index = FakeVectorIndex()
        service = DeleteDocumentService(
            documents,
            FakeChunks(),
            index,
            storage,
            FakeAuthorization(),
        )
        service._authorization.delete = False

        with pytest.raises(PermissionDeniedError):
            await service.execute(make_user(), document.id)

        assert await documents.get(document.id) == document
        assert index.delete_calls == []
        assert storage.delete_calls == []

    asyncio.run(scenario())


def test_delete_document_without_objects_repo_uses_metadata_key() -> None:
    async def scenario() -> None:
        document = make_document(space=make_space())
        documents = FakeDocuments()
        documents.items[document.id] = document
        storage = FakeStorage()
        key = document.metadata["original_object_key"]
        storage.items[key] = b"data"
        service = DeleteDocumentService(
            documents,
            FakeChunks(),
            FakeVectorIndex(),
            storage,
            FakeAuthorization(),
        )

        result = await service.execute(make_user(), document.id)

        assert result.objects_deleted == 1
        assert key in storage.delete_calls
        assert storage.items == {}

    asyncio.run(scenario())


def test_get_original_returns_presigned_url_with_clamped_ttl() -> None:
    async def scenario() -> None:
        document = make_document(space=make_space())
        documents = FakeDocuments()
        documents.items[document.id] = document
        storage = FakeStorage()
        key = document.metadata["original_object_key"]
        storage.items[key] = b"original-bytes"
        service = GetOriginalDocumentService(
            documents, storage, FakeAuthorization(), FakeSettings()
        )

        result = await service.execute(make_user(), document.id)
        assert result.object_key == key
        assert result.url is not None and "expires=900" in result.url
        assert result.expires_s == 900
        assert result.filename == document.filename

        clamped = await service.execute(make_user(), document.id, expires_s=5_000)
        assert clamped.expires_s == 900

        short = await service.execute(make_user(), document.id, expires_s=30)
        assert short.expires_s == 30

        with pytest.raises(ValidationError):
            await service.execute(make_user(), document.id, expires_s=0)

        with pytest.raises(NotFoundError):
            await service.execute(make_user(), uuid4())

    asyncio.run(scenario())


def test_get_original_streams_bytes() -> None:
    async def scenario() -> None:
        document = make_document(space=make_space())
        documents = FakeDocuments()
        documents.items[document.id] = document
        storage = FakeStorage()
        storage.items[document.metadata["original_object_key"]] = b"streamed-data"
        service = GetOriginalDocumentService(
            documents, storage, FakeAuthorization(), FakeSettings()
        )

        chunks = [chunk async for chunk in service.open_stream(make_user(), document.id)]

        assert b"".join(chunks) == b"streamed-data"

    asyncio.run(scenario())


def test_get_original_uses_object_repository_before_metadata() -> None:
    async def scenario() -> None:
        object_id = uuid4()
        document = make_document(
            space=make_space(),
            object_key=None,
            original_object_id=object_id,
        )
        documents = FakeDocuments()
        documents.items[document.id] = document
        objects = FakeObjects()
        objects.items[object_id] = StoredObject(
            id=object_id,
            object_key="tenant/from-repository/original.pdf",
        )
        storage = FakeStorage()
        storage.items["tenant/from-repository/original.pdf"] = b"pdf"
        service = GetOriginalDocumentService(
            documents,
            storage,
            FakeAuthorization(),
            FakeSettings(),
            objects=objects,
        )

        result = await service.execute(make_user(), document.id)

        assert result.object_key == "tenant/from-repository/original.pdf"

    asyncio.run(scenario())


def test_get_original_denied_and_missing() -> None:
    async def scenario() -> None:
        document = make_document(space=make_space())
        documents = FakeDocuments()
        documents.items[document.id] = document
        storage = FakeStorage()
        storage.items[document.metadata["original_object_key"]] = b"data"
        auth = FakeAuthorization()
        service = GetOriginalDocumentService(documents, storage, auth, FakeSettings())

        auth.read = False
        with pytest.raises(PermissionDeniedError):
            await service.execute(make_user(), document.id)

        auth.read = True
        document_without_key = make_document(space=make_space(), object_key=None)
        documents.items[document_without_key.id] = document_without_key
        with pytest.raises(NotFoundError):
            await service.execute(make_user(), document_without_key.id)

    asyncio.run(scenario())


def test_delete_document_authorizes_before_reading() -> None:
    """REQ-B6: порядок «authorize → read/mark/delete» (M-1)."""

    async def scenario() -> None:
        class RecordingDocuments(FakeDocuments):
            def __init__(self, calls: list[str]) -> None:
                super().__init__()
                self._calls = calls

            async def get(self, document_id):
                self._calls.append("read")
                return await super().get(document_id)

        class RecordingAuthorization(FakeAuthorization):
            def __init__(self, calls: list[str]) -> None:
                super().__init__()
                self._calls = calls

            async def can_delete_document(self, user, document_id):
                self._calls.append("authorize")
                return await super().can_delete_document(user, document_id)

        document = make_document(space=make_space())
        calls: list[str] = []
        documents = RecordingDocuments(calls)
        documents.items[document.id] = document
        auth = RecordingAuthorization(calls)
        index = FakeVectorIndex()
        service = DeleteDocumentService(
            documents, FakeChunks(), index, FakeStorage(), auth
        )

        result = await service.execute(make_user(), document.id)

        assert result.deleted is True
        assert calls[0] == "authorize"
        assert calls.count("authorize") == 1
        assert calls.count("read") == 1

        # Отказ ACL на существующем документе — authorize всё равно первый,
        # деструктивных операций и повторных чтений нет.
        document2 = make_document(space=make_space())
        documents.items[document2.id] = document2
        calls.clear()
        auth.delete = False
        delete_calls_before = len(index.delete_calls)
        with pytest.raises(PermissionDeniedError):
            await service.execute(make_user(), document2.id)
        assert calls[0] == "authorize"
        assert len(index.delete_calls) == delete_calls_before

        # Отсутствующий документ идемпотентен: deleted=False, без удалений.
        calls.clear()
        auth.delete = True
        missing = await service.execute(make_user(), uuid4())
        assert missing.deleted is False
        assert calls[0] == "authorize"
        assert len(index.delete_calls) == delete_calls_before

    asyncio.run(scenario())
