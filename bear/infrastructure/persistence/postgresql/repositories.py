"""Async-репозитории PostgreSQL (SQLAlchemy 2, REQ-B7).

Классы реализуют порты ``bear.domain.ports``. Каждый мутирующий метод
завершает свою транзакцию (``commit``) и не меняет переданные доменные
объекты: изменения возвращаются как новые frozen dataclass-ы.

Ошибки уникальности (active job, checksum, sequence) транслируются в
``ConflictError`` без текста SQL и значений полей. DSN/URL никогда не
попадают в сообщения.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import and_, delete, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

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
from bear.infrastructure.persistence.postgresql.models import (
    ChunkRow,
    DocumentRow,
    IngestionJobRow,
    SpaceMembershipRow,
    SpaceRetrievalConfigRow,
    SpaceRow,
    StoredObjectRow,
    TenantRow,
    UserRow,
)

__all__ = [
    "PostgresChunkRepository",
    "PostgresDocumentRepository",
    "PostgresIngestionJobRepository",
    "PostgresRepositories",
    "PostgresSpaceMembershipRepository",
    "PostgresSpaceRepository",
    "PostgresSpaceRetrievalConfigRepository",
    "PostgresStoredObjectRepository",
    "PostgresTenantRepository",
    "PostgresUserRepository",
    "build_postgres_repositories",
]

_ACTIVE_JOB_STATUSES = (
    IngestionJobStatus.QUEUED.value,
    IngestionJobStatus.PROCESSING.value,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class _BaseRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _commit(self) -> None:
        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError("database constraint violation") from exc


class PostgresTenantRepository(_BaseRepository):
    async def create(self, tenant: Tenant) -> Tenant:
        self._session.add(TenantRow.from_domain(tenant))
        await self._commit()
        return tenant

    async def get(self, tenant_id: UUID) -> Tenant | None:
        row = await self._session.get(TenantRow, tenant_id)
        return None if row is None else row.to_domain()


class PostgresUserRepository(_BaseRepository):
    async def create(self, user: User) -> User:
        self._session.add(UserRow.from_domain(user))
        await self._commit()
        return user

    async def get(self, user_id: UUID) -> User | None:
        row = await self._session.get(UserRow, user_id)
        return None if row is None else row.to_domain()

    async def find_by_external_subject(self, external_subject: str) -> User | None:
        stmt = select(UserRow).where(UserRow.external_subject == external_subject)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return None if row is None else row.to_domain()


class PostgresSpaceRepository(_BaseRepository):
    async def create(self, space: Space) -> Space:
        self._session.add(SpaceRow.from_domain(space))
        await self._commit()
        return space

    async def get(self, space_id: UUID) -> Space | None:
        row = await self._session.get(SpaceRow, space_id)
        return None if row is None else row.to_domain()

    async def list_for_user(self, user_id: UUID) -> list[Space]:
        stmt = (
            select(SpaceRow)
            .join(SpaceMembershipRow, SpaceMembershipRow.space_id == SpaceRow.id)
            .where(SpaceMembershipRow.user_id == user_id)
            .order_by(SpaceRow.created_at.asc(), SpaceRow.id.asc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [row.to_domain() for row in rows]


class PostgresSpaceMembershipRepository(_BaseRepository):
    async def get(self, space_id: UUID, user_id: UUID) -> SpaceMembership | None:
        row = await self._session.get(SpaceMembershipRow, (space_id, user_id))
        return None if row is None else row.to_domain()

    async def list_for_space(self, space_id: UUID) -> list[SpaceMembership]:
        stmt = (
            select(SpaceMembershipRow)
            .where(SpaceMembershipRow.space_id == space_id)
            .order_by(SpaceMembershipRow.user_id.asc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [row.to_domain() for row in rows]

    async def upsert(self, membership: SpaceMembership) -> SpaceMembership:
        row = await self._session.get(
            SpaceMembershipRow, (membership.space_id, membership.user_id)
        )
        if row is None:
            self._session.add(SpaceMembershipRow.from_domain(membership))
        else:
            row.role = str(membership.role)
            row.permissions = dict(membership.permissions)
        await self._commit()
        return membership


class PostgresDocumentRepository(_BaseRepository):
    async def create(self, document: Document) -> Document:
        self._session.add(DocumentRow.from_domain(document))
        await self._commit()
        return document

    async def get(self, document_id: UUID) -> Document | None:
        row = await self._session.get(DocumentRow, document_id)
        if row is None or row.deleted_at is not None:
            return None
        return row.to_domain()

    async def update(self, document: Document) -> Document:
        row = await self._session.get(DocumentRow, document.id)
        if row is None or row.deleted_at is not None:
            raise NotFoundError("document not found")

        updated = replace(document, updated_at=_utcnow())
        row.tenant_id = updated.tenant_id
        row.space_id = updated.space_id
        row.owner_id = updated.owner_id
        row.original_object_id = updated.original_object_id
        row.filename = updated.filename
        row.mime_type = updated.mime_type
        row.size = updated.size
        row.checksum = updated.checksum
        row.status = str(updated.status)
        row.version = updated.version
        row.created_at = updated.created_at
        row.updated_at = updated.updated_at
        row.deleted_at = updated.deleted_at
        row.meta = dict(updated.metadata)
        await self._commit()
        return updated

    async def delete(self, document_id: UUID) -> bool:
        row = await self._session.get(DocumentRow, document_id)
        if row is None or row.deleted_at is not None:
            return False
        row.deleted_at = _utcnow()
        await self._commit()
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
        stmt = (
            select(DocumentRow)
            .where(
                DocumentRow.tenant_id == tenant_id,
                DocumentRow.space_id == space_id,
                DocumentRow.deleted_at.is_(None),
            )
            .order_by(DocumentRow.created_at.desc(), DocumentRow.id.asc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [row.to_domain() for row in rows]

    async def find_by_checksum(self, space_id: UUID, checksum: str) -> Document | None:
        stmt = (
            select(DocumentRow)
            .where(
                DocumentRow.space_id == space_id,
                DocumentRow.checksum == checksum,
                DocumentRow.deleted_at.is_(None),
            )
            .order_by(DocumentRow.created_at.desc(), DocumentRow.id.asc())
            .limit(1)
        )
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return None if row is None else row.to_domain()


class PostgresIngestionJobRepository(_BaseRepository):
    async def create(self, job: IngestionJob) -> IngestionJob:
        self._session.add(IngestionJobRow.from_domain(job))
        await self._commit()
        return job

    async def get(self, job_id: UUID) -> IngestionJob | None:
        row = await self._session.get(IngestionJobRow, job_id)
        return None if row is None else row.to_domain()

    async def update(self, job: IngestionJob) -> IngestionJob:
        row = await self._session.get(IngestionJobRow, job.id)
        if row is None:
            raise NotFoundError("ingestion job not found")
        row.document_id = job.document_id
        row.document_version = job.document_version
        row.status = str(job.status)
        row.priority = job.priority
        row.created_at = job.created_at
        row.started_at = job.started_at
        row.finished_at = job.finished_at
        row.error = job.error
        row.attempts = job.attempts
        row.worker_id = job.worker_id
        row.meta = dict(job.metadata)
        await self._commit()
        return job

    async def claim_next(self, worker_id: str) -> IngestionJob | None:
        stmt = (
            select(IngestionJobRow)
            .where(IngestionJobRow.status == IngestionJobStatus.QUEUED.value)
            .order_by(
                IngestionJobRow.priority.desc(),
                IngestionJobRow.created_at.asc(),
                IngestionJobRow.id.asc(),
            )
            .with_for_update(skip_locked=True)
            .limit(1)
        )
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return None
        row.status = IngestionJobStatus.PROCESSING.value
        row.worker_id = worker_id
        row.started_at = _utcnow()
        row.attempts = row.attempts + 1
        await self._commit()
        return row.to_domain()

    async def claim(self, job_id: UUID, worker_id: str) -> IngestionJob | None:
        """CAS-claim: ``UPDATE … WHERE status='QUEUED' RETURNING *``.

        Строка блокируется на время UPDATE, поэтому два worker-а не
        получат один job даже без ``SELECT FOR UPDATE``.
        """

        stmt = (
            update(IngestionJobRow)
            .where(
                and_(
                    IngestionJobRow.id == job_id,
                    IngestionJobRow.status == IngestionJobStatus.QUEUED.value,
                )
            )
            .values(
                status=IngestionJobStatus.PROCESSING.value,
                worker_id=worker_id,
                started_at=_utcnow(),
            )
            .returning(IngestionJobRow)
        )
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        await self._commit()
        return None if row is None else row.to_domain()


class PostgresChunkRepository(_BaseRepository):
    async def create_many(self, chunks: Sequence[Chunk]) -> int:
        materialized = tuple(chunks)
        if not materialized:
            return 0
        self._session.add_all([ChunkRow.from_domain(chunk) for chunk in materialized])
        await self._commit()
        return len(materialized)

    async def list_by_document_version(
        self,
        document_id: UUID,
        version: int,
    ) -> list[Chunk]:
        stmt = (
            select(ChunkRow)
            .where(
                ChunkRow.document_id == document_id,
                ChunkRow.document_version == version,
            )
            .order_by(ChunkRow.sequence.asc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [row.to_domain() for row in rows]

    async def list_by_parent(
        self,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        stmt = (
            select(ChunkRow)
            .where(
                ChunkRow.document_id == document_id,
                ChunkRow.document_version == version,
                ChunkRow.parent_id == parent_id,
            )
            .order_by(ChunkRow.chunk_order.asc(), ChunkRow.sequence.asc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [row.to_domain() for row in rows]

    async def delete_by_document(
        self,
        document_id: UUID,
        *,
        version: int | None = None,
    ) -> int:
        stmt = delete(ChunkRow).where(ChunkRow.document_id == document_id)
        if version is not None:
            stmt = stmt.where(ChunkRow.document_version == version)
        result = cast("CursorResult[Any]", await self._session.execute(stmt))
        await self._commit()
        return int(result.rowcount or 0)


class PostgresSpaceRetrievalConfigRepository(_BaseRepository):
    async def get(self, space_id: UUID) -> SpaceRetrievalConfig | None:
        row = await self._session.get(SpaceRetrievalConfigRow, space_id)
        return None if row is None else row.to_domain()

    async def upsert(self, config: SpaceRetrievalConfig) -> SpaceRetrievalConfig:
        row = await self._session.get(SpaceRetrievalConfigRow, config.space_id)
        if row is None:
            self._session.add(SpaceRetrievalConfigRow.from_domain(config))
            await self._commit()
            return config

        updated = replace(config, created_at=row.created_at, updated_at=_utcnow())
        row.chunking_config = dict(updated.chunking_config)
        row.dense_model_id = updated.dense_model_id
        row.sparse_model_id = updated.sparse_model_id
        row.rerank_model_id = updated.rerank_model_id
        row.config_hash = updated.config_hash
        row.collection_name = updated.collection_name
        row.updated_at = updated.updated_at
        await self._commit()
        return updated


class PostgresStoredObjectRepository(_BaseRepository):
    """Объекты S3/MinIO; связь с документом живёт в ``metadata``."""

    async def create(self, stored_object: StoredObject) -> StoredObject:
        self._session.add(StoredObjectRow.from_domain(stored_object))
        await self._commit()
        return stored_object

    async def get(self, object_id: UUID) -> StoredObject | None:
        row = await self._session.get(StoredObjectRow, object_id)
        return None if row is None else row.to_domain()

    async def list_by_document(
        self,
        document_id: UUID,
        document_version: int | None = None,
    ) -> list[StoredObject]:
        stmt = select(StoredObjectRow).where(
            StoredObjectRow.meta["document_id"].astext == str(document_id)
        )
        if document_version is not None:
            stmt = stmt.where(
                StoredObjectRow.meta["document_version"].astext
                == str(document_version)
            )
        stmt = stmt.order_by(StoredObjectRow.id.asc())
        rows = (await self._session.execute(stmt)).scalars().all()
        return [row.to_domain() for row in rows]

    async def delete(self, object_id: UUID) -> bool:
        row = await self._session.get(StoredObjectRow, object_id)
        if row is None:
            return False
        await self._session.delete(row)
        await self._commit()
        return True


class PostgresRepositories:
    """Набор репозиториев, разделяющих одну ``AsyncSession``."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.tenant = PostgresTenantRepository(session)
        self.user = PostgresUserRepository(session)
        self.space = PostgresSpaceRepository(session)
        self.membership = PostgresSpaceMembershipRepository(session)
        self.document = PostgresDocumentRepository(session)
        self.job = PostgresIngestionJobRepository(session)
        self.chunk = PostgresChunkRepository(session)
        self.retrieval_config = PostgresSpaceRetrievalConfigRepository(session)
        self.object = PostgresStoredObjectRepository(session)


def build_postgres_repositories(session: AsyncSession) -> PostgresRepositories:
    """Фабрика для composition root и integration-тестов."""

    return PostgresRepositories(session)
