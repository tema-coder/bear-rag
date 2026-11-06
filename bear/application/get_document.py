"""GetDocumentService: чтение документа с проверкой ACL (REQ-B6)."""

from __future__ import annotations

from uuid import UUID

from bear.domain.entities import Document, User
from bear.domain.errors import NotFoundError, PermissionDeniedError
from bear.domain.ports import AuthorizationProvider, DocumentRepository

__all__ = ["GetDocumentService"]


class GetDocumentService:
    """Возвращает документ, если пользователь имеет право читать его."""

    def __init__(
        self,
        documents: DocumentRepository,
        authorization: AuthorizationProvider,
    ) -> None:
        self._documents = documents
        self._authorization = authorization

    async def execute(self, user: User, document_id: UUID) -> Document:
        if not await self._authorization.can_read_document(user, document_id):
            raise PermissionDeniedError("document read is forbidden")
        document = await self._documents.get(document_id)
        if document is None:
            raise NotFoundError("document not found")
        return document
