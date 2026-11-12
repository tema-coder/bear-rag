"""In-memory репозитории BEAR для dev/стенда и unit-тестов.

Повторяют семантику PostgreSQL-адаптера: soft delete документов, unique
active job, unique checksum внутри space, ``list_by_parent`` в
``chunk_order``. Доменные объекты не мутируются — изменения возвращаются
новыми объектами.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID

from bear.domain.entities import (
    Chunk,
    Document,
    IngestionJob,
    Space,
    SpaceMembership,
    SpaceRetrievalConfig,
    StoredObject,
    Tenant,
    User,
)
from bear.domain.enums import IngestionJobStatus
from bear.domain.errors import ConflictError, NotFoundError, ValidationError

__all__ = [
    "InMemoryChunkRepository",
    "InMemoryDocumentRepository",
    "InMemoryIngestionJobRepository",
    "InMemoryRepositories",
    "InMemorySpaceMembershipRepository",
    "InMemorySpaceRepository",
    "InMemorySpaceRetrievalConfigRepository",
    "InMemoryStoredObjectRepository",
    "InMemoryTenantRepository",
    "InMemoryUserRepository",
    "build_memory_repositories",
]

_ACTIVE_JOB_STATUSES = (
    IngestionJobStatus.QUEUED,
    IngestionJobStatus.PROCESSING,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class InMemoryTenantRepository:
    def __init__(self) -> None:
        self._items: dict[UUID, Tenant] = {}

    async def create(self, tenant: Tenant) -> Tenant:
        if tenant.id in self._items:
            raise ConflictError("tenant already exists")
        self._items[tenant.id] = tenant
        return tenant

    async def get(self, tenant_id: UUID) -> Tenant | None:
        return self._items.get(tenant_id)


class InMemoryUserRepository:
    def __init__(self) -> None:
        self._items: dict[UUID, User] = {}

    async def create(self, user: User) -> User:
        if user.id in self._items:
            raise ConflictError("user already exists")
        if any(
            item.external_subject == user.external_subject
            for item in self._items.values()
        ):
            raise ConflictError("external subject already exists")
        self._items[user.id] = user
        return user

    async def get(self, user_id: UUID) -> User | None:
        return self._items.get(user_id)

    async def find_by_external_subject(self, external_subject: str) -> User | None:
        for user in self._items.values():
            if user.external_subject == external_subject:
                return user
        return None


class InMemorySpaceMembershipRepository:
    def __init__(self) -> None:
        self._items: dict[tuple[UUID, UUID], SpaceMembership] = {}

    async def get(self, space_id: UUID, user_id: UUID) -> SpaceMembership | None:
        return self._items.get((space_id, user_id))

    async def list_for_space(self, space_id: UUID) -> list[SpaceMembership]:
        items = [
            membership
            for (stored_space_id, _), membership in self._items.items()
            if stored_space_id == space_id
        ]
        return sorted(items, key=lambda item: str(item.user_id))

    async def upsert(self, membership: SpaceMembership) -> SpaceMembership:
        self._items[(membership.space_id, membership.user_id)] = membership
        return membership


class InMemorySpaceRepository:
    def __init__(
        self,
        memberships: InMemorySpaceMembershipRepository | None = None,
    ) -> None:
        self._items: dict[UUID, Space] = {}
        self._memberships = memberships or InMemorySpaceMembershipRepository()

    async def create(self, space: Space) -> Space:
        if space.id in self._items:
            raise ConflictError("space already exists")
        self._items[space.id] = space
        return space

    async def get(self, space_id: UUID) -> Space | None:
        return self._items.get(space_id)

    async def list_for_user(self, user_id: UUID) -> list[Space]:
        space_ids = {
            space_id
            for (space_id, stored_user_id) in self._memberships._items
            if stored_user_id == user_id
        }
        spaces = [space for space_id, space in self._items.items() if space_id in space_ids]
        return sorted(spaces, key=lambda item: (item.created_at, str(item.id)))


class InMemoryDocumentRepository:
    def __init__(self) -> None:
        self._items: dict[UUID, Document] = {}

    @staticmethod
    def _checksum_owner(
        items: dict[UUID, Document],
        space_id: UUID,
        checksum: str | None,
        *,
        exclude_id: UUID | None = None,
    ) -> UUID | None:
        if checksum is None:
            return None
        for document in items.values():
            if (
                document.id != exclude_id
                and document.space_id == space_id
                and document.checksum == checksum
                and document.deleted_at is None
            ):
                return document.id
        return None

    async def create(self, document: Document) -> Document:
        if document.id in self._items:
            raise ConflictError("document already exists")
        if self._checksum_owner(self._items, document.space_id, document.checksum):
            raise ConflictError("document checksum already exists in space")
        self._items[document.id] = document
        return document

    async def get(self, document_id: UUID) -> Document | None:
        document = self._items.get(document_id)
        if document is None or document.deleted_at is not None:
            return None
        return document

    async def update(self, document: Document) -> Document:
        stored = self._items.get(document.id)
        if stored is None or stored.deleted_at is not None:
            raise NotFoundError("document not found")
        if self._checksum_owner(
            self._items,
            document.space_id,
            document.checksum,
            exclude_id=document.id,
        ):
            raise ConflictError("document checksum already exists in space")
        updated = replace(document, updated_at=_utcnow())
        self._items[document.id] = updated
        return updated

    async def delete(self, document_id: UUID) -> bool:
        stored = self._items.get(document_id)
        if stored is None or stored.deleted_at is not None:
            return False
        self._items[document_id] = replace(stored, deleted_at=_utcnow())
        return True

    async def list_by_space(
        self,
        tenant_id: UUID,
        space_id: UUID,
        *,
        limit: int,
        offset: int,
    ) -> list[Document]:
        if limit < 0 or offset < 0:
            raise ValidationError("limit and offset must be non-negative")
        documents = [
            document
            for document in self._items.values()
            if document.tenant_id == tenant_id
            and document.space_id == space_id
            and document.deleted_at is None
        ]
        documents.sort(key=lambda item: (item.created_at, str(item.id)), reverse=True)
        return documents[offset : offset + limit]

    async def find_by_checksum(self, space_id: UUID, checksum: str) -> Document | None:
        matches = [
            document
            for document in self._items.values()
            if document.space_id == space_id
            and document.checksum == checksum
            and document.deleted_at is None
        ]
        if not matches:
            return None
        matches.sort(key=lambda item: (item.created_at, str(item.id)), reverse=True)
        return matches[0]


class InMemoryIngestionJobRepository:
    def __init__(self) -> None:
        self._items: dict[UUID, IngestionJob] = {}

    @staticmethod
    def _has_active_conflict(
        items: dict[UUID, IngestionJob],
        job: IngestionJob,
        *,
        exclude_id: UUID | None = None,
    ) -> bool:
        if job.status not in _ACTIVE_JOB_STATUSES:
            return False
        return any(
            other.id != exclude_id
            and other.document_id == job.document_id
            and other.document_version == job.document_version
            and other.status in _ACTIVE_JOB_STATUSES
            for other in items.values()
        )

    async def create(self, job: IngestionJob) -> IngestionJob:
        if job.id in self._items:
            raise ConflictError("ingestion job already exists")
        if self._has_active_conflict(self._items, job):
            raise ConflictError("active ingestion job already exists")
        self._items[job.id] = job
        return job

    async def get(self, job_id: UUID) -> IngestionJob | None:
        return self._items.get(job_id)

    async def update(self, job: IngestionJob) -> IngestionJob:
        if job.id not in self._items:
            raise NotFoundError("ingestion job not found")
        if self._has_active_conflict(self._items, job, exclude_id=job.id):
            raise ConflictError("active ingestion job already exists")
        self._items[job.id] = job
        return job

    async def claim_next(self, worker_id: str) -> IngestionJob | None:
        queued = [
            job for job in self._items.values() if job.status is IngestionJobStatus.QUEUED
        ]
        if not queued:
            return None
        queued.sort(key=lambda item: (-item.priority, item.created_at, str(item.id)))
        job = replace(
            queued[0],
            status=IngestionJobStatus.PROCESSING,
            worker_id=worker_id,
            started_at=_utcnow(),
            attempts=queued[0].attempts + 1,
        )
        self._items[job.id] = job
        return job

    async def claim(self, job_id: UUID, worker_id: str) -> IngestionJob | None:
        """Атомарный (в рамках процесса) claim конкретного job-а."""

        job = self._items.get(job_id)
        if job is None or job.status is not IngestionJobStatus.QUEUED:
            return None
        claimed = replace(
            job,
            status=IngestionJobStatus.PROCESSING,
            worker_id=worker_id,
            started_at=_utcnow(),
        )
        self._items[claimed.id] = claimed
        return claimed


class InMemoryChunkRepository:
    def __init__(self) -> None:
        self._items: dict[UUID, Chunk] = {}

    async def create_many(self, chunks: Sequence[Chunk]) -> int:
        materialized = tuple(chunks)
        if not materialized:
            return 0

        seen: set[tuple[UUID, int, int]] = set()
        for chunk in materialized:
            key = (chunk.document_id, chunk.document_version, chunk.sequence)
            if key in seen or any(
                (stored.document_id, stored.document_version, stored.sequence) == key
                for stored in self._items.values()
            ):
                raise ConflictError("chunk sequence already exists")
            seen.add(key)
        if any(chunk.id in self._items for chunk in materialized):
            raise ConflictError("chunk already exists")

        for chunk in materialized:
            self._items[chunk.id] = chunk
        return len(materialized)

    async def list_by_document_version(
        self,
        document_id: UUID,
        version: int,
    ) -> list[Chunk]:
        chunks = [
            chunk
            for chunk in self._items.values()
            if chunk.document_id == document_id and chunk.document_version == version
        ]
        return sorted(chunks, key=lambda item: item.sequence)

    async def list_by_parent(
        self,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        chunks = [
            chunk
            for chunk in self._items.values()
            if chunk.document_id == document_id
            and chunk.document_version == version
            and chunk.parent_id == parent_id
        ]
        return sorted(chunks, key=lambda item: (item.chunk_order, item.sequence))

    async def delete_by_document(
        self,
        document_id: UUID,
        *,
        version: int | None = None,
    ) -> int:
        keys = [
            chunk_id
            for chunk_id, chunk in self._items.items()
            if chunk.document_id == document_id
            and (version is None or chunk.document_version == version)
        ]
        for chunk_id in keys:
            del self._items[chunk_id]
        return len(keys)


class InMemorySpaceRetrievalConfigRepository:
    def __init__(self) -> None:
        self._items: dict[UUID, SpaceRetrievalConfig] = {}

    async def get(self, space_id: UUID) -> SpaceRetrievalConfig | None:
        return self._items.get(space_id)

    async def upsert(self, config: SpaceRetrievalConfig) -> SpaceRetrievalConfig:
        stored = self._items.get(config.space_id)
        if stored is None:
            self._items[config.space_id] = config
            return config
        updated = replace(config, created_at=stored.created_at, updated_at=_utcnow())
        self._items[config.space_id] = updated
        return updated


class InMemoryStoredObjectRepository:
    """Объекты S3/MinIO; связь с документом хранится в ``metadata``."""

    def __init__(self) -> None:
        self._items: dict[UUID, StoredObject] = {}

    async def create(self, stored_object: StoredObject) -> StoredObject:
        if stored_object.id in self._items:
            raise ConflictError("stored object already exists")
        if any(
            item.object_key == stored_object.object_key
            for item in self._items.values()
        ):
            raise ConflictError("stored object key already exists")
        self._items[stored_object.id] = stored_object
        return stored_object

    async def get(self, object_id: UUID) -> StoredObject | None:
        return self._items.get(object_id)

    async def list_by_document(
        self,
        document_id: UUID,
        document_version: int | None = None,
    ) -> list[StoredObject]:
        items = [
            item
            for item in self._items.values()
            if str(item.metadata.get("document_id")) == str(document_id)
            and (
                document_version is None
                or str(item.metadata.get("document_version")) == str(document_version)
            )
        ]
        return sorted(items, key=lambda item: str(item.id))

    async def delete(self, object_id: UUID) -> bool:
        if object_id not in self._items:
            return False
        del self._items[object_id]
        return True


class InMemoryRepositories:
    """Набор in-memory репозиториев с общим хранилищем членства."""

    def __init__(self) -> None:
        self.tenant = InMemoryTenantRepository()
        self.user = InMemoryUserRepository()
        self.membership = InMemorySpaceMembershipRepository()
        self.space = InMemorySpaceRepository(self.membership)
        self.document = InMemoryDocumentRepository()
        self.job = InMemoryIngestionJobRepository()
        self.chunk = InMemoryChunkRepository()
        self.retrieval_config = InMemorySpaceRetrievalConfigRepository()
        self.object = InMemoryStoredObjectRepository()


def build_memory_repositories() -> InMemoryRepositories:
    return InMemoryRepositories()
