"""Доменные ошибки BEAR.

Модуль зависит только от стандартной библиотеки. У каждой ошибки есть
стабильный ``code`` для единого конверта ошибок API (Приложение G):
``{"error": {"code": ..., "message": ...}}``. Тексты ошибок не должны
содержать секретов, URL хранилищ или текст документов.
"""

from __future__ import annotations

__all__ = [
    "BearError",
    "ConfigurationError",
    "ConflictError",
    "DiagnosticsForbiddenError",
    "ModelUnavailableError",
    "NotFoundError",
    "ObjectStorageUnavailableError",
    "PermissionDeniedError",
    "ValidationError",
    "VectorStoreUnavailableError",
]


class BearError(Exception):
    """Базовое исключение домена.

    ``code`` — machine-readable код для API. Наследники переопределяют его
    значением по умолчанию; вызывающий код может передать свой код явно.
    """

    code = "internal_error"

    def __init__(self, message: str = "", *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class ConfigurationError(BearError):
    """Невалидная конфигурация или неполный ACL-скоуп."""

    code = "configuration_error"


class NotFoundError(BearError):
    """Запрошенный объект не найден."""

    code = "not_found"


class PermissionDeniedError(BearError):
    """Операция запрещена ACL."""

    code = "forbidden"


class ValidationError(BearError):
    """Некорректные входные данные (запрос, DTO, вектор)."""

    code = "validation_error"


class ConflictError(BearError):
    """Конфликт состояния (идемпотентность, дубль, параллельная запись)."""

    code = "conflict"


class ModelUnavailableError(BearError):
    """Модель недоступна: нет весов, таймаут или 5xx Infinity."""

    code = "model_unavailable"

    def __init__(
        self,
        message: str = "",
        *,
        code: str | None = None,
        role: str | None = None,
        model_name: str | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.role = role
        self.model_name = model_name


class VectorStoreUnavailableError(BearError):
    """Векторное хранилище недоступно."""

    code = "vector_store_unavailable"


class ObjectStorageUnavailableError(BearError):
    """Объектное хранилище (MinIO/S3) недоступно."""

    code = "object_storage_unavailable"


class DiagnosticsForbiddenError(PermissionDeniedError):
    """Запрошенная диагностика поиска недоступна роли пользователя."""

    code = "diagnostics_forbidden"
