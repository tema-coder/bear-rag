"""GetOriginalDocumentService: presigned URL или поток оригинала (REQ-B6).

TTL presigned URL всегда ≤ 900 секунд. Оригинал ищется по
``Document.original_object_id`` (если передан репозиторий объектов), затем
по metadata ``original_object_key`` (его пишет upload), затем по списку
объектов документа с ``kind=original``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from bear.domain.entities import Document, User
from bear.domain.errors import (
    NotFoundError,
    PermissionDeniedError,
    ValidationError,
)
from bear.domain.ports import (
    AuthorizationProvider,
    DocumentRepository,
    ObjectStorage,
    StoredObjectRepository,
)

__all__ = ["MAX_PRESIGNED_TTL_S", "GetOriginalDocumentService", "OriginalDocument"]

MAX_PRESIGNED_TTL_S = 900


@dataclass(frozen=True, slots=True)
class OriginalDocument:
    """Результат получения оригинала: ссылка и/или ключ объекта."""

    document_id: UUID
    object_key: str
    url: str | None = None
    expires_s: int = MAX_PRESIGNED_TTL_S
    filename: str | None = None
    mime_type: str | None = None


class GetOriginalDocumentService:
    """Выдаёт presigned URL (302) либо поток байтов оригинала."""

    def __init__(
        self,
        documents: DocumentRepository,
        storage: ObjectStorage,
        authorization: AuthorizationProvider,
        settings: Any,
        *,
        objects: StoredObjectRepository | None = None,
    ) -> None:
        self._documents = documents
        self._storage = storage
        self._authorization = authorization
        self._settings = settings
        self._objects = objects

    async def execute(
        self,
        user: User,
        document_id: UUID,
        *,
        expires_s: int | None = None,
    ) -> OriginalDocument:
        document = await self._authorized_document(user, document_id)
        key = await self._object_key(document)
        ttl = _ttl(self._settings, expires_s)
        url = await self._storage.presigned_url(key, expires_s=ttl)
        return OriginalDocument(
            document_id=document.id,
            object_key=key,
            url=url,
            expires_s=ttl,
            filename=document.filename,
            mime_type=document.mime_type,
        )

    async def open_stream(
        self,
        user: User,
        document_id: UUID,
    ) -> AsyncIterator[bytes]:
        """Потоковая отдача оригинала (fallback, если presigned недоступен)."""

        document = await self._authorized_document(user, document_id)
        key = await self._object_key(document)
        async for chunk in self._storage.open_stream(key):
            yield chunk

    async def _authorized_document(self, user: User, document_id: UUID) -> Document:
        if not await self._authorization.can_read_document(user, document_id):
            raise PermissionDeniedError("document read is forbidden")
        document = await self._documents.get(document_id)
        if document is None:
            raise NotFoundError("document not found")
        return document

    async def _object_key(self, document: Document) -> str:
        if self._objects is not None and document.original_object_id is not None:
            original = await self._objects.get(document.original_object_id)
            if original is not None:
                return original.object_key

        metadata_key = document.metadata.get("original_object_key")
        if isinstance(metadata_key, str) and metadata_key.strip():
            return metadata_key

        if self._objects is not None:
            for item in await self._objects.list_by_document(
                document.id, document.version
            ):
                if item.metadata.get("kind", "original") == "original":
                    return item.object_key
        raise NotFoundError("original document object not found")


def _ttl(settings: Any, expires_s: int | None) -> int:
    if expires_s is None:
        ttl = int(getattr(settings, "presigned_ttl_s", MAX_PRESIGNED_TTL_S))
    else:
        ttl = int(expires_s)
    if ttl < 1:
        raise ValidationError("presigned URL TTL must be at least 1 second")
    return min(ttl, MAX_PRESIGNED_TTL_S)
