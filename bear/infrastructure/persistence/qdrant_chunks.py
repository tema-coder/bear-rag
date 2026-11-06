"""``ChunkRepository.list_by_parent`` поверх Qdrant (для стенда).

В проде источник чанков — PostgreSQL; на стенде parent expansion читает
payload из Qdrant, чтобы не поднимать PG. Репозиторий фиксирует ACL-скоуп
tenant/space на конструкторе: метод протокола ``list_by_parent`` не получает
scope, а поиск без tenant/space запрещён (REQ-R10).
"""

from __future__ import annotations

from uuid import UUID

from bear.domain.dto import RetrievalScope
from bear.domain.entities import Chunk
from bear.domain.ports import VectorIndex

__all__ = ["QdrantChunkRepository"]


class QdrantChunkRepository:
    """Реализация parent-scroll части ``ChunkRepository`` через ``VectorIndex``."""

    def __init__(
        self,
        index: VectorIndex,
        *,
        tenant_id: str,
        space_id: str,
    ) -> None:
        self._index = index
        self._scope = RetrievalScope(tenant_id=tenant_id, space_id=space_id)

    async def list_by_parent(
        self,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        """Возвращает чанки родителя в ``chunk_order`` (лимит 200)."""

        return await self._index.scroll_by_parent(
            self._scope,
            document_id,
            version,
            parent_id,
        )
