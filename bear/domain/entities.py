"""Сущности домена BEAR.

Все сущности — frozen dataclass-ы со ``slots``. Поля — только примитивы,
``UUID``/``datetime``, кортежи и вложенные доменные DTO. Никаких ORM-моделей,
клиентов хранилищ или torch-тензоров здесь быть не может (TECH-2).

Входные metadata/sequences копируются в ``__post_init__``: вызывающий код,
передавшей словарь или список, не может позже изменить состояние сущности.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from bear.domain.enums import (
    ContentBlockType,
    DocumentStatus,
    IngestionJobStatus,
    ModelRole,
    ParentKind,
    Role,
)
from bear.domain.errors import ValidationError

__all__ = [
    "Chunk",
    "CollectionSpec",
    "ContentBlock",
    "Document",
    "IngestionJob",
    "ModelDescriptor",
    "ParsedDocument",
    "Space",
    "SpaceMembership",
    "SpaceRetrievalConfig",
    "SparseVector",
    "StoredObject",
    "Tenant",
    "User",
    "VectorPoint",
]


def _utcnow() -> datetime:
    """Текущее время в UTC (timezone-aware)."""

    return datetime.now(UTC)


def _copy_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    """Возвращает независимую shallow-копию metadata."""

    return dict(value)


@dataclass(frozen=True, slots=True)
class Tenant:
    """Организация-тенант (корень изоляции данных)."""

    name: str
    id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=_utcnow)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class User:
    """Пользователь BEAR, связанный с внешним subject (OIDC/dev)."""

    external_subject: str
    email: str | None = None
    display_name: str | None = None
    id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=_utcnow)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class Space:
    """Пространство документов внутри тенанта."""

    tenant_id: UUID
    name: str
    id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=_utcnow)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class SpaceMembership:
    """Членство пользователя в space с ролью и permissions."""

    space_id: UUID
    user_id: UUID
    role: Role
    permissions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "permissions", _copy_metadata(self.permissions))


@dataclass(frozen=True, slots=True)
class Document:
    """Документ — system of record в PostgreSQL."""

    tenant_id: UUID
    space_id: UUID
    filename: str
    id: UUID = field(default_factory=uuid4)
    owner_id: UUID | None = None
    original_object_id: UUID | None = None
    mime_type: str | None = None
    size: int = 0
    checksum: str | None = None
    status: DocumentStatus = DocumentStatus.UPLOADING
    version: int = 1
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)
    deleted_at: datetime | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class StoredObject:
    """Объект в S3/MinIO: оригинал, изображение или attachment."""

    object_key: str
    id: UUID = field(default_factory=uuid4)
    mime_type: str | None = None
    size: int = 0
    checksum: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class IngestionJob:
    """Задача асинхронной ингестии документа."""

    document_id: UUID
    id: UUID = field(default_factory=uuid4)
    document_version: int = 1
    status: IngestionJobStatus = IngestionJobStatus.QUEUED
    priority: int = 1
    created_at: datetime = field(default_factory=_utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    attempts: int = 0
    worker_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class Chunk:
    """Чанк документа (постоянная сущность PostgreSQL/Qdrant)."""

    document_id: UUID
    sequence: int
    text: str
    id: UUID = field(default_factory=uuid4)
    document_version: int = 1
    token_count: int = 0
    text_for_embedding: str | None = None
    parent_id: str | None = None
    parent_kind: ParentKind = ParentKind.NONE
    chunk_order: int = 0
    breadcrumb: str | None = None
    block_type: ContentBlockType = ContentBlockType.TEXT
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class SpaceRetrievalConfig:
    """Retrieval-конфигурация space: чанкинг, модели, коллекция."""

    space_id: UUID
    chunking_config: Mapping[str, Any]
    dense_model_id: str
    sparse_model_id: str
    config_hash: str
    collection_name: str
    rerank_model_id: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "chunking_config", _copy_metadata(self.chunking_config))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class ContentBlock:
    """Блок контента распарсенного документа."""

    type: ContentBlockType
    content: str | bytes
    position: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Результат парсинга — вход для чанкинга."""

    document_id: UUID
    text: str = ""
    blocks: tuple[ContentBlock, ...] = ()
    attachments: tuple[StoredObject, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        object.__setattr__(self, "attachments", tuple(self.attachments))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class SparseVector:
    """Разреженный вектор: параллельные кортежи индексов и весов."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        indices = tuple(int(index) for index in self.indices)
        values = tuple(float(value) for value in self.values)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "values", values)
        if len(indices) != len(values):
            raise ValidationError(
                "SparseVector indices and values must have the same length"
            )
        if any(index < 0 for index in indices):
            raise ValidationError("SparseVector indices must be non-negative")


@dataclass(frozen=True, slots=True)
class VectorPoint:
    """Точка векторного индекса."""

    id: UUID
    dense: tuple[float, ...]
    sparse: SparseVector
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dense", tuple(float(value) for value in self.dense))
        object.__setattr__(self, "payload", _copy_metadata(self.payload))


@dataclass(frozen=True, slots=True)
class ModelDescriptor:
    """Полное описание модели из манифеста (REQ-M8)."""

    id: str
    role: ModelRole
    provider: str
    source: str
    model_name: str | None = None
    path: str | None = None
    revision: str | None = None
    dimension: int | None = None
    pooling: str | None = None
    normalize: bool = True
    dtype: str = "float32"
    max_tokens: int | None = None
    license: str = ""
    sha256: str = ""
    available: bool = False
    loaded: bool = False
    query_instruction: str | None = None
    trust_remote_code: bool = False


@dataclass(frozen=True, slots=True)
class CollectionSpec:
    """Спецификация Qdrant-коллекции для ``ensure_collection``."""

    name: str
    dense_dimension: int
    sparse: bool = True
    distance: str = "Cosine"
    config_hash: str = ""
    payload_schema_version: int = 1
    dense_model_id: str | None = None
    sparse_model_id: str | None = None
