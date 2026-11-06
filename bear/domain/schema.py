"""Схема payload Qdrant и валидация точек (Приложение C ТЗ).

Модуль доменный: не импортирует ``qdrant_client`` и не выполняет I/O.
Константы и функции используются адаптерами ``QdrantVectorIndex`` и
``InMemoryVectorIndex`` как единый контракт payload/векторов.

``CollectionSpec`` определён в :mod:`bear.domain.entities` (S1-T1) и здесь
только реэкспортируется, чтобы не дублировать сущность.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any
from uuid import UUID

from bear.domain.entities import Chunk, CollectionSpec, VectorPoint
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ConfigurationError, ValidationError

__all__ = [
    "PARENT_MAX_CHUNKS",
    "PAYLOAD_INDEXES",
    "PAYLOAD_KEYS",
    "REQUIRED_PAYLOAD_KEYS",
    "SCHEMA_VERSION",
    "CollectionSpec",
    "build_payload",
    "chunk_from_payload",
    "collection_name",
    "missing_keys",
    "validate_payload",
    "validate_point",
    "validate_sparse_vector",
    "validate_vector",
]

SCHEMA_VERSION = 1
"""Версия BEAR-схемы payload (Приложение C.1)."""

PARENT_MAX_CHUNKS = 200
"""Максимум чанков родителя при ``scroll_by_parent`` (Приложение C.2)."""

PAYLOAD_KEYS: tuple[str, ...] = (
    "schema_version",
    "chunk_id",
    "document_id",
    "document_version",
    "sequence",
    "tenant_id",
    "space_id",
    "parent_id",
    "parent_kind",
    "chunk_order",
    "block_type",
    "breadcrumb",
    "token_count",
    "mime_type",
    "filename",
    "text",
    "text_for_embedding",
    "table_representation",
    "config_hash",
    "dense_model_id",
    "sparse_model_id",
    "created_at",
)

REQUIRED_PAYLOAD_KEYS: tuple[str, ...] = (
    "schema_version",
    "chunk_id",
    "document_id",
    "document_version",
    "sequence",
    "tenant_id",
    "space_id",
    "parent_kind",
    "chunk_order",
    "block_type",
    "token_count",
    "filename",
    "text",
    "config_hash",
    "dense_model_id",
    "sparse_model_id",
    "created_at",
)

PAYLOAD_INDEXES: Mapping[str, str] = MappingProxyType(
    {
        "tenant_id": "keyword",
        "space_id": "keyword",
        "document_id": "keyword",
        "parent_id": "keyword",
        "parent_kind": "keyword",
        "block_type": "keyword",
        "document_version": "integer",
        "sequence": "integer",
        "chunk_order": "integer",
        "config_hash": "keyword",
        "mime_type": "keyword",
    }
)
"""Payload-индексы коллекции (Приложение C.2), тип — ``keyword``/``integer``."""

_PARENT_KINDS = frozenset(item.value for item in ParentKind)
_BLOCK_TYPES = frozenset(item.value for item in ContentBlockType)


def _as_enum_value(value: Any, enum_type: type[ParentKind | ContentBlockType]) -> Any:
    """Преобразует enum/строку в строковое значение, не мутируя вход."""

    if isinstance(value, enum_type):
        return value.value
    try:
        return enum_type(str(value)).value
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"invalid {enum_type.__name__} value: {value!r}"
        ) from exc


def _iso_utc(value: datetime | str | None) -> str:
    """ISO-8601 в UTC; строки принимаются как уже готовое значение."""

    if value is None:
        return datetime.now(UTC).isoformat()
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return moment.astimezone(UTC).isoformat()
    return str(value)


def build_payload(
    chunk: Chunk,
    *,
    tenant_id: str | UUID,
    space_id: str | UUID,
    filename: str,
    config_hash: str,
    dense_model_id: str,
    sparse_model_id: str,
    mime_type: str | None = None,
    table_representation: str | None = None,
    created_at: datetime | str | None = None,
    schema_version: int = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Собирает payload точки по BEAR-схеме (Приложение C.1).

    Возвращает новый словарь; ``chunk`` и его metadata не изменяются.
    ``created_at`` по умолчанию — текущее UTC-время.
    """

    payload: dict[str, Any] = {
        "schema_version": int(schema_version),
        "chunk_id": str(chunk.id),
        "document_id": str(chunk.document_id),
        "document_version": int(chunk.document_version),
        "sequence": int(chunk.sequence),
        "tenant_id": str(tenant_id),
        "space_id": str(space_id),
        "parent_id": None if chunk.parent_id is None else str(chunk.parent_id),
        "parent_kind": _as_enum_value(chunk.parent_kind, ParentKind),
        "chunk_order": int(chunk.chunk_order),
        "block_type": _as_enum_value(chunk.block_type, ContentBlockType),
        "breadcrumb": chunk.breadcrumb,
        "token_count": int(chunk.token_count),
        "mime_type": mime_type,
        "filename": str(filename),
        "text": chunk.text,
        "text_for_embedding": chunk.text_for_embedding,
        "table_representation": table_representation,
        "config_hash": str(config_hash),
        "dense_model_id": str(dense_model_id),
        "sparse_model_id": str(sparse_model_id),
        "created_at": _iso_utc(created_at),
    }
    return payload


def missing_keys(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Возвращает отсутствующие/пустые (``None``) обязательные ключи payload."""

    return tuple(
        key for key in REQUIRED_PAYLOAD_KEYS if key not in payload or payload[key] is None
    )


def _reject_non_finite(value: Any, *, path: str) -> None:
    """Рекурсивно отклоняет ``nan``/``inf`` в payload."""

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"payload field {path!r} must be finite")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_non_finite(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_non_finite(item, path=f"{path}[{index}]")


def validate_payload(payload: Mapping[str, Any]) -> None:
    """Проверяет обязательные ключи и конечность чисел payload.

    Не изменяет входной словарь. ``nan``/``inf`` → ``ValidationError``
    (REQ-R4/AC S1-T3), отсутствие обязательного ключа → ``ValidationError``.
    """

    if not isinstance(payload, Mapping):
        raise ValidationError("Qdrant payload must be a mapping")
    absent = missing_keys(payload)
    if absent:
        raise ValidationError(
            "Qdrant payload is missing required keys: " + ", ".join(absent)
        )
    _reject_non_finite(payload, path="payload")
    if payload.get("parent_kind") not in _PARENT_KINDS:
        raise ValidationError(
            f"Qdrant payload parent_kind must be one of {sorted(_PARENT_KINDS)}"
        )
    if payload.get("block_type") not in _BLOCK_TYPES:
        raise ValidationError(
            f"Qdrant payload block_type must be one of {sorted(_BLOCK_TYPES)}"
        )
    if not str(payload.get("chunk_id", "")).strip():
        raise ValidationError("Qdrant payload chunk_id must be a non-empty string")


def validate_vector(
    vector: Sequence[float],
    *,
    dimension: int | None = None,
    name: str = "dense",
) -> tuple[float, ...]:
    """Валидирует dense-вектор: конечность и (опционально) размерность."""

    values = tuple(float(value) for value in vector)
    if dimension is not None and len(values) != dimension:
        raise ValidationError(
            f"{name} vector dimension mismatch: expected {dimension}, got {len(values)}"
        )
    if any(not math.isfinite(value) for value in values):
        raise ValidationError(f"{name} vector must contain only finite values")
    return values


def validate_sparse_vector(
    indices: Sequence[int],
    values: Sequence[float],
    *,
    name: str = "sparse",
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Валидирует sparse-вектор: длины, неотрицательные индексы, конечность."""

    index_tuple = tuple(int(index) for index in indices)
    value_tuple = tuple(float(value) for value in values)
    if len(index_tuple) != len(value_tuple):
        raise ValidationError(f"{name} indices and values must have the same length")
    if any(index < 0 for index in index_tuple):
        raise ValidationError(f"{name} indices must be non-negative")
    if any(not math.isfinite(value) for value in value_tuple):
        raise ValidationError(f"{name} values must be finite")
    return index_tuple, value_tuple


def validate_point(point: VectorPoint, spec: CollectionSpec) -> None:
    """Валидирует точку до записи: payload, ``point.id == chunk.id``, векторы."""

    payload = dict(point.payload)
    validate_payload(payload)
    if str(payload.get("chunk_id")) != str(point.id):
        raise ValidationError(
            "point.id must equal payload.chunk_id (AC S1-T3/Приложение C.2)"
        )
    validate_vector(point.dense, dimension=spec.dense_dimension)
    validate_sparse_vector(point.sparse.indices, point.sparse.values)
    if not spec.sparse and (point.sparse.indices or point.sparse.values):
        raise ValidationError("collection has no sparse vector, but point.sparse is set")


def chunk_from_payload(point_id: str | UUID, payload: Mapping[str, Any]) -> Chunk:
    """Восстанавливает ``Chunk`` из payload точки Qdrant.

    ``point_id`` — id точки (он же ``chunk.id``). Новый объект, payload не
    изменяется. Битые обязательные поля → ``ValidationError``.
    """

    validate_payload(payload)
    try:
        document_id = UUID(str(payload["document_id"]))
        chunk_id = UUID(str(point_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValidationError("Qdrant payload contains invalid UUID identifiers") from exc
    try:
        parent_kind = ParentKind(str(payload["parent_kind"]))
        block_type = ContentBlockType(str(payload["block_type"]))
    except ValueError as exc:
        raise ValidationError("Qdrant payload contains invalid enum values") from exc
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        sequence=int(payload["sequence"]),
        text=str(payload["text"]),
        document_version=int(payload["document_version"]),
        token_count=int(payload.get("token_count", 0)),
        text_for_embedding=(
            None
            if payload.get("text_for_embedding") is None
            else str(payload["text_for_embedding"])
        ),
        parent_id=None if payload.get("parent_id") is None else str(payload["parent_id"]),
        parent_kind=parent_kind,
        chunk_order=int(payload.get("chunk_order", 0)),
        breadcrumb=None if payload.get("breadcrumb") is None else str(payload["breadcrumb"]),
        block_type=block_type,
    )


def collection_name(config_hash: str, *, prefix: str = "rag_stand") -> str:
    """Имя коллекции ``<prefix>_<hash16>`` (Приложение C.2)."""

    normalized = str(config_hash).strip()
    if len(normalized) < 16:
        raise ConfigurationError("config_hash must contain at least 16 hex characters")
    if not prefix:
        raise ConfigurationError("collection prefix must not be empty")
    return f"{prefix}_{normalized[:16]}"
