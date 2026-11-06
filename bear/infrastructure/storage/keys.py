"""Ключи объектного хранилища BEAR (REQ-B9).

Ключ строится только из проверенных компонентов. Абсолютные пути,
``..``, пустые сегменты и обратные слэши отвергаются до вызова S3/MinIO:
ключ не должен позволять выйти за пределы пространства документа.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from bear.domain.errors import ValidationError

__all__ = [
    "MAX_OBJECT_KEY_LENGTH",
    "document_object_key",
    "validate_object_key",
]

MAX_OBJECT_KEY_LENGTH = 1024


def validate_object_key(key: str) -> str:
    """Проверяет ключ объекта; возвращает его без изменений.

    Запрещено: пустой ключ, абсолютный путь, ``.``/``..`` сегменты,
    двойные слэши, обратные слэши, NUL и превышение лимита S3-ключа.
    """

    if not isinstance(key, str) or not key.strip():
        raise ValidationError("object key must be a non-empty string")
    if len(key) > MAX_OBJECT_KEY_LENGTH:
        raise ValidationError(
            f"object key must be at most {MAX_OBJECT_KEY_LENGTH} characters"
        )
    if key.startswith(("/", "\\")):
        raise ValidationError("object key must be relative")
    if "\\" in key or "\x00" in key:
        raise ValidationError("object key contains forbidden characters")
    parts = key.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValidationError("object key contains an empty or traversal segment")
    return key


def _safe_component(value: object, name: str) -> str:
    text = str(value).strip()
    if not text or "/" in text or "\\" in text or text in {".", ".."}:
        raise ValidationError(f"{name} is not a safe object key component")
    return text


def document_object_key(
    *,
    tenant_id: UUID | str,
    space_id: UUID | str,
    document_id: UUID | str,
    version: int,
    filename: str,
    kind: str = "original",
) -> str:
    """Ключ по архитектуре ``tenant/.../documents/.../versions/.../...``."""

    if int(version) < 1:
        raise ValidationError("document version must be >= 1")
    safe_filename = Path(filename).name
    if not safe_filename or safe_filename != filename or ".." in Path(filename).parts:
        raise ValidationError("filename is not a safe object key component")
    key = "/".join(
        (
            "tenant",
            _safe_component(tenant_id, "tenant_id"),
            "spaces",
            _safe_component(space_id, "space_id"),
            "documents",
            _safe_component(document_id, "document_id"),
            "versions",
            str(int(version)),
            _safe_component(kind, "kind"),
            _safe_component(safe_filename, "filename"),
        )
    )
    return validate_object_key(key)
