"""DeleteDocumentService: soft delete + векторы + объекты (REQ-B6/B17).

Порядок: authorize → загрузить документ → удалить векторы в ACL-скоупе →
удалить объекты S3 → удалить чанки → soft-delete документа.

``authorize`` выполняется первым. Чтение документа идёт после него и служит
двум целям: полезная нагрузка (tenant/space/version) при разрешённом удалении
и идемпотентная классификация отсутствующего документа (``deleted=False``),
поэтому повторный DELETE отвечает так же, как первый. Если документ существует,
но authorize отказал — ``PermissionDeniedError``; данные наружу не отдаются.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from bear.domain.dto import RetrievalScope
from bear.domain.entities import Document, User
from bear.domain.errors import PermissionDeniedError
from bear.domain.ports import (
    AuthorizationProvider,
    ChunkRepository,
    DocumentRepository,
    ObjectStorage,
    StoredObjectRepository,
    VectorIndex,
)

__all__ = ["DeleteDocumentService", "DeleteResult"]


@dataclass(frozen=True, slots=True)
class DeleteResult:
    """Итог удаления; ``deleted=False`` — документ уже скрыт."""

    document_id: UUID
    deleted: bool
    vectors_deleted: int = 0
    objects_deleted: int = 0
    chunks_deleted: int = 0


class DeleteDocumentService:
    """Удаляет данные документа, сохраняя soft-delete в PostgreSQL."""

    def __init__(
        self,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        index: VectorIndex,
        storage: ObjectStorage,
        authorization: AuthorizationProvider,
        *,
        objects: StoredObjectRepository | None = None,
    ) -> None:
        self._documents = documents
        self._chunks = chunks
        self._index = index
        self._storage = storage
        self._authorization = authorization
        self._objects = objects

    async def execute(self, user: User, document_id: UUID) -> DeleteResult:
        # REQ-B6: authorize раньше любых чтений/изменений хранилищ.
        allowed = await self._authorization.can_delete_document(user, document_id)
        document = await self._documents.get(document_id)
        if document is None:
            # Повторный DELETE: документ уже soft-deleted/не существует.
            return DeleteResult(document_id=document_id, deleted=False)
        if not allowed:
            raise PermissionDeniedError("document delete is forbidden")

        scope = _scope(document)
        vectors_deleted = await self._index.delete_by_document(
            scope, document.id, None
        )
        objects_deleted = await self._delete_objects(document)
        chunks_deleted = await self._chunks.delete_by_document(document.id)
        deleted = await self._documents.delete(document.id)
        return DeleteResult(
            document_id=document.id,
            deleted=bool(deleted),
            vectors_deleted=int(vectors_deleted),
            objects_deleted=int(objects_deleted),
            chunks_deleted=int(chunks_deleted),
        )

    async def _delete_objects(self, document: Document) -> int:
        keys: list[str] = []
        object_ids: list[UUID] = []
        if self._objects is not None:
            for item in await self._objects.list_by_document(document.id):
                if item.object_key not in keys:
                    keys.append(item.object_key)
                    object_ids.append(item.id)

        metadata_key = document.metadata.get("original_object_key")
        if (
            isinstance(metadata_key, str)
            and metadata_key.strip()
            and metadata_key not in keys
        ):
            keys.append(metadata_key)

        removed = 0
        for key in keys:
            if await self._storage.delete(key):
                removed += 1
        if self._objects is not None:
            for object_id in object_ids:
                await self._objects.delete(object_id)
        return removed


def _scope(document: Document) -> RetrievalScope:
    return RetrievalScope(
        tenant_id=str(document.tenant_id),
        space_id=str(document.space_id),
        document_id=document.id,
        document_version=document.version,
    )
