"""Fake-порты для unit-тестов ingestion без инфраструктуры."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from bear.domain.dto import RetrievalScope
from bear.domain.entities import (
    Chunk,
    Document,
    IngestionJob,
    ParsedDocument,
    Space,
    SpaceRetrievalConfig,
    SparseVector,
    StoredObject,
    User,
    VectorPoint,
)
from bear.domain.enums import ContentBlockType, IngestionJobStatus, ParentKind
from bear.domain.errors import (
    ConflictError,
    ModelUnavailableError,
    NotFoundError,
    ObjectStorageUnavailableError,
    VectorStoreUnavailableError,
)


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class FakeSettings:
    chunking: dict[str, Any] = field(
        default_factory=lambda: {
            "strategy": "recursive",
            "chunk_size": 200,
            "overlap": 0,
        }
    )
    max_upload_bytes: int = 10_000
    presigned_ttl_s: int = 900
    max_chunks_per_document: int = 1_000
    dense_model_id: str = "dense-test"
    sparse_model_id: str = "sparse-test"

    def chunking_config(self) -> dict[str, Any]:
        return dict(self.chunking)


class FakeCache:
    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        return self.items.get(key)

    async def set(self, key: str, value: str, *, ttl_s: int) -> None:
        self.items[key] = value
        self.ttls[key] = ttl_s

    async def delete(self, key: str) -> bool:
        return self.items.pop(key, None) is not None


class FakeDocuments:
    def __init__(self) -> None:
        self.items: dict[UUID, Document] = {}
        self.created: list[Document] = []
        self.updated: list[Document] = []
        self.deleted: list[UUID] = []

    async def create(self, document: Document) -> Document:
        if document.checksum is not None and any(
            item.space_id == document.space_id
            and item.checksum == document.checksum
            and item.deleted_at is None
            for item in self.items.values()
        ):
            raise ConflictError("document checksum already exists in space")
        self.items[document.id] = document
        self.created.append(document)
        return document

    async def get(self, document_id: UUID) -> Document | None:
        document = self.items.get(document_id)
        if document is None or document.deleted_at is not None:
            return None
        return document

    async def update(self, document: Document) -> Document:
        if document.id not in self.items:
            raise NotFoundError("document not found")
        updated = replace(document, updated_at=utcnow())
        self.items[document.id] = updated
        self.updated.append(updated)
        return updated

    async def delete(self, document_id: UUID) -> bool:
        document = self.items.get(document_id)
        if document is None or document.deleted_at is not None:
            return False
        self.items[document_id] = replace(document, deleted_at=utcnow())
        self.deleted.append(document_id)
        return True

    async def list_by_space(
        self,
        tenant_id: UUID,
        space_id: UUID,
        *,
        limit: int,
        offset: int,
    ) -> list[Document]:
        visible = [
            item
            for item in self.items.values()
            if item.tenant_id == tenant_id
            and item.space_id == space_id
            and item.deleted_at is None
        ]
        return visible[offset : offset + limit]

    async def find_by_checksum(
        self,
        space_id: UUID,
        checksum: str,
    ) -> Document | None:
        for item in self.items.values():
            if (
                item.space_id == space_id
                and item.checksum == checksum
                and item.deleted_at is None
            ):
                return item
        return None


class FakeObjects:
    def __init__(self) -> None:
        self.items: dict[UUID, StoredObject] = {}

    async def create(self, stored_object: StoredObject) -> StoredObject:
        self.items[stored_object.id] = stored_object
        return stored_object

    async def get(self, object_id: UUID) -> StoredObject | None:
        return self.items.get(object_id)

    async def list_by_document(
        self,
        document_id: UUID,
        document_version: int | None = None,
    ) -> list[StoredObject]:
        result = []
        for item in self.items.values():
            if str(item.metadata.get("document_id")) != str(document_id):
                continue
            if (
                document_version is not None
                and int(item.metadata.get("document_version", 0)) != document_version
            ):
                continue
            result.append(item)
        return result

    async def delete(self, object_id: UUID) -> bool:
        return self.items.pop(object_id, None) is not None


class FakeJobs:
    def __init__(self) -> None:
        self.items: dict[UUID, IngestionJob] = {}
        self.updated_statuses: list[IngestionJobStatus] = []

    async def create(self, job: IngestionJob) -> IngestionJob:
        if any(
            item.document_id == job.document_id
            and item.document_version == job.document_version
            and item.status in (IngestionJobStatus.QUEUED, IngestionJobStatus.PROCESSING)
            for item in self.items.values()
        ):
            raise ConflictError("active ingestion job already exists")
        self.items[job.id] = job
        return job

    async def get(self, job_id: UUID) -> IngestionJob | None:
        return self.items.get(job_id)

    async def update(self, job: IngestionJob) -> IngestionJob:
        if job.id not in self.items:
            raise NotFoundError("ingestion job not found")
        self.items[job.id] = job
        self.updated_statuses.append(job.status)
        return job

    async def claim_next(self, worker_id: str) -> IngestionJob | None:
        for job in self.items.values():
            if job.status is IngestionJobStatus.QUEUED:
                claimed = replace(
                    job,
                    status=IngestionJobStatus.PROCESSING,
                    worker_id=worker_id,
                    attempts=job.attempts + 1,
                    started_at=utcnow(),
                )
                self.items[job.id] = claimed
                return claimed
        return None


class FakeChunks:
    def __init__(self) -> None:
        self.items: dict[UUID, Chunk] = {}
        self.created_batches: list[tuple[Chunk, ...]] = []
        self.deleted: list[UUID] = []

    async def create_many(self, chunks: Sequence[Chunk]) -> int:
        materialized = tuple(chunks)
        for chunk in materialized:
            if any(
                stored.document_id == chunk.document_id
                and stored.document_version == chunk.document_version
                and stored.sequence == chunk.sequence
                for stored in self.items.values()
            ):
                raise ConflictError("chunk sequence already exists")
        for chunk in materialized:
            self.items[chunk.id] = chunk
        self.created_batches.append(materialized)
        return len(materialized)

    async def list_by_document_version(
        self,
        document_id: UUID,
        version: int,
    ) -> list[Chunk]:
        result = [
            chunk
            for chunk in self.items.values()
            if chunk.document_id == document_id
            and chunk.document_version == version
        ]
        return sorted(result, key=lambda item: item.sequence)

    async def list_by_parent(
        self,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        return [
            chunk
            for chunk in await self.list_by_document_version(document_id, version)
            if chunk.parent_id == parent_id
        ]

    async def delete_by_document(
        self,
        document_id: UUID,
        *,
        version: int | None = None,
    ) -> int:
        keys = [
            chunk_id
            for chunk_id, chunk in self.items.items()
            if chunk.document_id == document_id
            and (version is None or chunk.document_version == version)
        ]
        for chunk_id in keys:
            del self.items[chunk_id]
        self.deleted.append(document_id)
        return len(keys)


class FakeStorage:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}
        self.put_calls: list[tuple[str, str]] = []
        self.delete_calls: list[str] = []
        self.presign_calls: list[tuple[str, int]] = []
        self.fail_put = False

    async def put(self, key: str, data: bytes, *, content_type: str) -> StoredObject:
        if self.fail_put:
            raise ObjectStorageUnavailableError("storage is down")
        payload = bytes(data)
        self.items[key] = payload
        self.put_calls.append((key, content_type))
        return StoredObject(
            object_key=key,
            mime_type=content_type,
            size=len(payload),
            checksum=hashlib.sha256(payload).hexdigest(),
        )

    async def get(self, key: str) -> bytes:
        if key not in self.items:
            raise NotFoundError("object not found")
        return self.items[key]

    async def open_stream(self, key: str) -> AsyncIterator[bytes]:
        data = await self.get(key)
        for index in range(0, len(data), 4):
            yield data[index : index + 4]

    async def delete(self, key: str) -> bool:
        self.delete_calls.append(key)
        return self.items.pop(key, None) is not None

    async def presigned_url(self, key: str, *, expires_s: int = 900) -> str:
        if key not in self.items:
            raise NotFoundError("object not found")
        self.presign_calls.append((key, expires_s))
        return f"memory://{key}?expires={expires_s}"


class FakePublisher:
    def __init__(self) -> None:
        self.published: list[IngestionJob] = []
        self.fail = False

    async def publish(self, job: IngestionJob) -> str:
        if self.fail:
            raise RuntimeError("redis is down? secret=do-not-leak")
        self.published.append(job)
        return f"1-{len(self.published)}"


class FakeSpaces:
    def __init__(self) -> None:
        self.items: dict[UUID, Space] = {}

    async def get(self, space_id: UUID) -> Space | None:
        return self.items.get(space_id)

    async def list_for_user(self, user_id: UUID) -> list[Space]:
        return list(self.items.values())


class FakeAuthorization:
    def __init__(self) -> None:
        self.upload = True
        self.read = True
        self.delete = True

    async def can_access_space(self, user: User, space_id: UUID) -> bool:
        return self.upload

    async def can_upload(self, user: User, space_id: UUID) -> bool:
        return self.upload

    async def can_search(self, user: User, space_id: UUID) -> bool:
        return True

    async def can_read_document(self, user: User, document_id: UUID) -> bool:
        return self.read

    async def can_delete_document(self, user: User, document_id: UUID) -> bool:
        return self.delete

    async def can_admin_space(self, user: User, space_id: UUID) -> bool:
        return True

    async def can_admin_system(self, user: User) -> bool:
        return True


class FakeEmbedding:
    def __init__(self, dimension: int = 2) -> None:
        self.dimension = dimension
        self.calls = 0
        self.fail = False
        self.fail_message = "model offline: https://secret-host/token"

    async def embed(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (self.dimension - 1)

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise ModelUnavailableError(self.fail_message)
        return [
            [1.0 + index, 0.0] for index, _ in enumerate(texts)
        ]

    async def embed_query(self, text: str) -> list[float]:
        return await self.embed(text)

    def info(self):
        return None


class FakeSparse:
    def __init__(self) -> None:
        self.calls = 0
        self.fail = False

    async def encode(self, text: str) -> SparseVector:
        return SparseVector(indices=(1,), values=(1.0,))

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        self.calls += 1
        if self.fail:
            raise ModelUnavailableError("sparse offline")
        return [SparseVector(indices=(index + 1,), values=(1.0,)) for index, _ in enumerate(texts)]

    async def encode_query(self, text: str) -> SparseVector:
        return await self.encode(text)

    def info(self):
        return None


class FakeVectorIndex:
    def __init__(self) -> None:
        self.points: dict[str, VectorPoint] = {}
        self.upsert_calls: list[tuple[VectorPoint, ...]] = []
        self.delete_calls: list[tuple[RetrievalScope, UUID, int | None]] = []
        self.fail_upsert = False
        self.fail_delete = False

    async def ensure_collection(self, spec) -> None:
        return None

    async def upsert(self, points: Sequence[VectorPoint]) -> int:
        if self.fail_upsert:
            raise VectorStoreUnavailableError("qdrant is down")
        materialized = tuple(points)
        self.upsert_calls.append(materialized)
        for point in materialized:
            self.points[str(point.id)] = point
        return len(materialized)

    async def delete_by_document(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int | None,
    ) -> int:
        if self.fail_delete:
            raise VectorStoreUnavailableError("qdrant is down")
        self.delete_calls.append((scope, document_id, version))
        keys = [
            key
            for key, point in self.points.items()
            if str(point.payload.get("document_id")) == str(document_id)
            and (version is None or int(point.payload.get("document_version")) == version)
        ]
        for key in keys:
            del self.points[key]
        return len(keys)

    async def search_dense(self, vector, scope, top_k):
        return []

    async def search_sparse(self, vector, scope, top_k):
        return []

    async def scroll_by_parent(self, scope, document_id, version, parent_id):
        return []

    async def stats(self, scope):
        raise NotImplementedError


class FakeParser:
    def __init__(self) -> None:
        self.calls = 0
        self.error: Exception | None = None
        self.text = "# Heading\n\nFirst paragraph.\n\nSecond paragraph."

    async def parse(self, document: Document, data: bytes) -> ParsedDocument:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ParsedDocument(
            document_id=document.id,
            text=self.text,
            metadata={"filename": document.filename},
        )


class FakeChunkingFactory:
    """Фабрика-стратегия: ``from_config`` возвращает саму себя."""

    def __init__(self) -> None:
        self.calls = 0
        self.error: Exception | None = None

    def from_config(self, config: Mapping[str, Any]):
        return self

    async def chunk(
        self,
        parsed: ParsedDocument,
        config: Mapping[str, Any],
    ) -> list[Chunk]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        version = int(config.get("document_version", 1))
        return [
            Chunk(
                document_id=parsed.document_id,
                document_version=version,
                sequence=0,
                text="First paragraph.",
                token_count=2,
                text_for_embedding="[Heading] First paragraph.",
                parent_id="h_1",
                parent_kind=ParentKind.SECTION,
                chunk_order=0,
                breadcrumb="Heading",
                block_type=ContentBlockType.TEXT,
            ),
            Chunk(
                document_id=parsed.document_id,
                document_version=version,
                sequence=1,
                text="| a | b |\n|---|---|\n| 1 | 2 |",
                token_count=6,
                text_for_embedding="[Heading] Table row a=1 b=2",
                parent_id="h_1",
                parent_kind=ParentKind.SECTION,
                chunk_order=1,
                breadcrumb="Heading",
                block_type=ContentBlockType.TABLE,
            ),
        ]


class FakeAttachments:
    def __init__(self) -> None:
        self.calls = 0
        self.items: list[StoredObject] = []
        self.error: Exception | None = None

    async def extract(self, parsed: ParsedDocument) -> list[StoredObject]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return list(self.items)


class FakeConfigs:
    def __init__(self, config: SpaceRetrievalConfig | None = None) -> None:
        self.config = config

    async def get(self, space_id: UUID) -> SpaceRetrievalConfig | None:
        return self.config

    async def upsert(self, config: SpaceRetrievalConfig) -> SpaceRetrievalConfig:
        self.config = config
        return config


def make_config(space_id: UUID) -> SpaceRetrievalConfig:
    return SpaceRetrievalConfig(
        space_id=space_id,
        chunking_config={"strategy": "recursive", "chunk_size": 200, "overlap": 0},
        dense_model_id="dense-test",
        sparse_model_id="sparse-test",
        config_hash="a" * 64,
        collection_name="rag_test_" + "a" * 16,
    )


def make_user() -> User:
    return User(external_subject="tester", email="tester@example.com")


def make_space() -> Space:
    return Space(tenant_id=UUID(int=1), name="space")


def make_document(
    *,
    space: Space,
    status=None,
    object_key: str | None = "tenant/t/spaces/s/documents/d/versions/1/original/doc.txt",
    original_object_id: UUID | None = None,
) -> Document:
    from bear.domain.enums import DocumentStatus

    return Document(
        tenant_id=space.tenant_id,
        space_id=space.id,
        filename="doc.txt",
        mime_type="text/plain",
        size=10,
        checksum="a" * 64,
        status=status or DocumentStatus.UPLOADED,
        original_object_id=original_object_id,
        metadata={} if object_key is None else {"original_object_key": object_key},
    )


def make_job(document: Document) -> IngestionJob:
    return IngestionJob(
        document_id=document.id,
        document_version=document.version,
        status=IngestionJobStatus.QUEUED,
    )
