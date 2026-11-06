"""SQLAlchemy 2 declarative-модели BEAR (Приложение D.1 ТЗ).

Схема повторяет D.1 один-в-один: имена таблиц/индексов, CHECK-ограничения,
partial unique indexes для активных job и checksum. Домен не зависит от этих
классов; маппинг ``row -> domain`` выполняют методы ``to_domain()``, обратный
маппинг — ``from_domain()``.

JSONB-колонка ``metadata`` в Python называется ``meta``: имя ``metadata``
занято ``DeclarativeBase.metadata``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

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
from bear.domain.enums import (
    ContentBlockType,
    DocumentStatus,
    IngestionJobStatus,
    ParentKind,
    Role,
)

__all__ = [
    "Base",
    "ChunkRow",
    "DocumentRow",
    "IngestionJobRow",
    "SpaceMembershipRow",
    "SpaceRetrievalConfigRow",
    "SpaceRow",
    "StoredObjectRow",
    "TenantRow",
    "UserRow",
]

_JSON_EMPTY = sa_text("'{}'::jsonb")
_NOW = sa_text("now()")
_UUID_DEFAULT = sa_text("gen_random_uuid()")


class Base(DeclarativeBase):
    """Базовый declarative-класс; ``metadata`` — цель Alembic autogenerate."""


def _uuid_pk() -> Mapped[UUID]:
    return mapped_column(PGUUID(as_uuid=True), primary_key=True, server_default=_UUID_DEFAULT)


def _metadata_column() -> Mapped[dict[str, Any]]:
    return mapped_column("metadata", JSONB, nullable=False, server_default=_JSON_EMPTY)


class TenantRow(Base):
    __tablename__ = "tenants"

    id: Mapped[UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self) -> Tenant:
        return Tenant(
            id=self.id,
            name=self.name,
            created_at=self.created_at,
            metadata=dict(self.meta),
        )

    @classmethod
    def from_domain(cls, tenant: Tenant) -> TenantRow:
        return cls(
            id=tenant.id,
            name=tenant.name,
            created_at=tenant.created_at,
            meta=dict(tenant.metadata),
        )


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = _uuid_pk()
    external_subject: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    email: Mapped[str | None] = mapped_column(String(320))
    display_name: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self) -> User:
        return User(
            id=self.id,
            external_subject=self.external_subject,
            email=self.email,
            display_name=self.display_name,
            created_at=self.created_at,
            metadata=dict(self.meta),
        )

    @classmethod
    def from_domain(cls, user: User) -> UserRow:
        return cls(
            id=user.id,
            external_subject=user.external_subject,
            email=user.email,
            display_name=user.display_name,
            created_at=user.created_at,
            meta=dict(user.metadata),
        )


class SpaceRow(Base):
    __tablename__ = "spaces"
    __table_args__ = (Index("ix_spaces_tenant", "tenant_id"),)

    id: Mapped[UUID] = _uuid_pk()
    tenant_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self) -> Space:
        return Space(
            id=self.id,
            tenant_id=self.tenant_id,
            name=self.name,
            created_at=self.created_at,
            metadata=dict(self.meta),
        )

    @classmethod
    def from_domain(cls, space: Space) -> SpaceRow:
        return cls(
            id=space.id,
            tenant_id=space.tenant_id,
            name=space.name,
            created_at=space.created_at,
            meta=dict(space.metadata),
        )


class SpaceMembershipRow(Base):
    __tablename__ = "space_memberships"
    __table_args__ = (
        CheckConstraint(
            "role IN ('USER','SPACE_ADMIN','SYSTEM_ADMIN')",
            name="ck_space_memberships_role",
        ),
    )

    space_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("spaces.id", ondelete="CASCADE"),
        primary_key=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    permissions: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_JSON_EMPTY
    )

    def to_domain(self) -> SpaceMembership:
        return SpaceMembership(
            space_id=self.space_id,
            user_id=self.user_id,
            role=Role(self.role),
            permissions=dict(self.permissions),
        )

    @classmethod
    def from_domain(cls, membership: SpaceMembership) -> SpaceMembershipRow:
        return cls(
            space_id=membership.space_id,
            user_id=membership.user_id,
            role=str(membership.role),
            permissions=dict(membership.permissions),
        )


class StoredObjectRow(Base):
    __tablename__ = "stored_objects"
    __table_args__ = (
        CheckConstraint("size >= 0", name="ck_stored_objects_size"),
    )

    id: Mapped[UUID] = _uuid_pk()
    object_key: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    mime_type: Mapped[str | None] = mapped_column(String(255))
    size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    checksum: Mapped[str | None] = mapped_column(String(128))
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self, created_at: datetime | None = None) -> StoredObject:
        # В D.1 у stored_objects нет created_at; сущность домена имеет
        # значение по умолчанию, поэтому подставляем текущее время.
        return StoredObject(
            id=self.id,
            object_key=self.object_key,
            mime_type=self.mime_type,
            size=self.size,
            checksum=self.checksum,
            metadata=dict(self.meta),
            **({} if created_at is None else {"created_at": created_at}),
        )

    @classmethod
    def from_domain(cls, stored_object: StoredObject) -> StoredObjectRow:
        return cls(
            id=stored_object.id,
            object_key=stored_object.object_key,
            mime_type=stored_object.mime_type,
            size=stored_object.size,
            checksum=stored_object.checksum,
            meta=dict(stored_object.metadata),
        )


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("size >= 0", name="ck_documents_size"),
        CheckConstraint(
            "status IN ('UPLOADING','UPLOADED','PROCESSING','READY','FAILED')",
            name="ck_documents_status",
        ),
        CheckConstraint("version > 0", name="ck_documents_version"),
        Index(
            "ix_documents_space",
            "tenant_id",
            "space_id",
            sa_text("created_at DESC"),
        ),
        Index(
            "ux_documents_space_checksum",
            "space_id",
            "checksum",
            unique=True,
            postgresql_where=sa_text("deleted_at IS NULL"),
        ),
    )

    id: Mapped[UUID] = _uuid_pk()
    tenant_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    space_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("spaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    owner_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("users.id")
    )
    original_object_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("stored_objects.id")
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    mime_type: Mapped[str | None] = mapped_column(String(255))
    size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    checksum: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("1"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self) -> Document:
        return Document(
            id=self.id,
            tenant_id=self.tenant_id,
            space_id=self.space_id,
            owner_id=self.owner_id,
            original_object_id=self.original_object_id,
            filename=self.filename,
            mime_type=self.mime_type,
            size=self.size,
            checksum=self.checksum,
            status=DocumentStatus(self.status),
            version=self.version,
            created_at=self.created_at,
            updated_at=self.updated_at,
            deleted_at=self.deleted_at,
            metadata=dict(self.meta),
        )

    @classmethod
    def from_domain(cls, document: Document) -> DocumentRow:
        return cls(
            id=document.id,
            tenant_id=document.tenant_id,
            space_id=document.space_id,
            owner_id=document.owner_id,
            original_object_id=document.original_object_id,
            filename=document.filename,
            mime_type=document.mime_type,
            size=document.size,
            checksum=document.checksum,
            status=str(document.status),
            version=document.version,
            created_at=document.created_at,
            updated_at=document.updated_at,
            deleted_at=document.deleted_at,
            meta=dict(document.metadata),
        )


class IngestionJobRow(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('QUEUED','PROCESSING','COMPLETED','FAILED')",
            name="ck_ingestion_jobs_status",
        ),
        Index("ix_jobs_status_created", "status", "created_at"),
        Index(
            "ux_jobs_active",
            "document_id",
            "document_version",
            unique=True,
            postgresql_where=sa_text("status IN ('QUEUED','PROCESSING')"),
        ),
    )

    id: Mapped[UUID] = _uuid_pk()
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("1"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    worker_id: Mapped[str | None] = mapped_column(String(128))
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self) -> IngestionJob:
        return IngestionJob(
            id=self.id,
            document_id=self.document_id,
            document_version=self.document_version,
            status=IngestionJobStatus(self.status),
            priority=self.priority,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            error=self.error,
            attempts=self.attempts,
            worker_id=self.worker_id,
            metadata=dict(self.meta),
        )

    @classmethod
    def from_domain(cls, job: IngestionJob) -> IngestionJobRow:
        return cls(
            id=job.id,
            document_id=job.document_id,
            document_version=job.document_version,
            status=str(job.status),
            priority=job.priority,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            error=job.error,
            attempts=job.attempts,
            worker_id=job.worker_id,
            meta=dict(job.metadata),
        )


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        CheckConstraint("token_count >= 0", name="ck_chunks_token_count"),
        CheckConstraint(
            "parent_kind IN ('section','document','none')",
            name="ck_chunks_parent_kind",
        ),
        CheckConstraint(
            "block_type IN ('text','table','image')",
            name="ck_chunks_block_type",
        ),
        UniqueConstraint(
            "document_id",
            "document_version",
            "sequence",
            name="uq_chunks_document_version_sequence",
        ),
        Index(
            "ix_chunks_parent",
            "document_id",
            "document_version",
            "parent_id",
            "chunk_order",
        ),
        Index(
            "ix_chunks_doc",
            "document_id",
            "document_version",
            "sequence",
        ),
        Index("ix_chunks_metadata", "metadata", postgresql_using="gin"),
    )

    id: Mapped[UUID] = _uuid_pk()
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    text_for_embedding: Mapped[str | None] = mapped_column(Text)
    parent_id: Mapped[str | None] = mapped_column(String(128))
    parent_kind: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default=sa_text("'none'")
    )
    chunk_order: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=sa_text("0")
    )
    breadcrumb: Mapped[str | None] = mapped_column(Text)
    block_type: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default=sa_text("'text'")
    )
    meta: Mapped[dict[str, Any]] = _metadata_column()

    def to_domain(self) -> Chunk:
        return Chunk(
            id=self.id,
            document_id=self.document_id,
            document_version=self.document_version,
            sequence=self.sequence,
            text=self.text,
            token_count=self.token_count,
            text_for_embedding=self.text_for_embedding,
            parent_id=self.parent_id,
            parent_kind=ParentKind(self.parent_kind),
            chunk_order=self.chunk_order,
            breadcrumb=self.breadcrumb,
            block_type=ContentBlockType(self.block_type),
            metadata=dict(self.meta),
        )

    @classmethod
    def from_domain(cls, chunk: Chunk) -> ChunkRow:
        return cls(
            id=chunk.id,
            document_id=chunk.document_id,
            document_version=chunk.document_version,
            sequence=chunk.sequence,
            text=chunk.text,
            token_count=chunk.token_count,
            text_for_embedding=chunk.text_for_embedding,
            parent_id=chunk.parent_id,
            parent_kind=str(chunk.parent_kind),
            chunk_order=chunk.chunk_order,
            breadcrumb=chunk.breadcrumb,
            block_type=str(chunk.block_type),
            meta=dict(chunk.metadata),
        )


class SpaceRetrievalConfigRow(Base):
    __tablename__ = "space_retrieval_configs"

    space_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("spaces.id", ondelete="CASCADE"),
        primary_key=True,
    )
    chunking_config: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    dense_model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    sparse_model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    rerank_model_id: Mapped[str | None] = mapped_column(String(128))
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_NOW
    )

    def to_domain(self) -> SpaceRetrievalConfig:
        return SpaceRetrievalConfig(
            space_id=self.space_id,
            chunking_config=dict(self.chunking_config),
            dense_model_id=self.dense_model_id,
            sparse_model_id=self.sparse_model_id,
            rerank_model_id=self.rerank_model_id,
            config_hash=self.config_hash,
            collection_name=self.collection_name,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )

    @classmethod
    def from_domain(cls, config: SpaceRetrievalConfig) -> SpaceRetrievalConfigRow:
        return cls(
            space_id=config.space_id,
            chunking_config=dict(config.chunking_config),
            dense_model_id=config.dense_model_id,
            sparse_model_id=config.sparse_model_id,
            rerank_model_id=config.rerank_model_id,
            config_hash=config.config_hash,
            collection_name=config.collection_name,
            created_at=config.created_at,
            updated_at=config.updated_at,
        )
