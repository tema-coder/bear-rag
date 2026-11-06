"""Доменные перечисления BEAR.

Значения совпадают с ограничениями PostgreSQL-схемы и payload Qdrant
(Приложения C/D ТЗ). Все enum-ы — ``StrEnum``: они сериализуются как строки
и не требуют отдельного маппера в JSON.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "ContentBlockType",
    "DocumentStatus",
    "IngestionJobStatus",
    "ModelRole",
    "ParentKind",
    "Role",
]


class DocumentStatus(StrEnum):
    """Статус жизненного цикла документа."""

    UPLOADING = "UPLOADING"
    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class IngestionJobStatus(StrEnum):
    """Статус задачи ингестии."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Role(StrEnum):
    """Роль пользователя в space (ACL)."""

    USER = "USER"
    SPACE_ADMIN = "SPACE_ADMIN"
    SYSTEM_ADMIN = "SYSTEM_ADMIN"


class ContentBlockType(StrEnum):
    """Тип блока контента в ``ParsedDocument`` / payload чанка."""

    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class ParentKind(StrEnum):
    """Тип родителя чанка (parent-child retrieval, ADR-015)."""

    SECTION = "section"
    DOCUMENT = "document"
    NONE = "none"


class ModelRole(StrEnum):
    """Роль модели в retrieval-контуре."""

    DENSE = "dense"
    SPARSE = "sparse"
    RERANK = "rerank"
