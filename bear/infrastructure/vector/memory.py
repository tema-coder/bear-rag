"""In-memory реализация ``VectorIndex`` для тестов и ``stand_smoke``.

Семантика совпадает с ``QdrantVectorIndex``: те же payload/векторные
инварианты, ACL-фильтр ``tenant_id`` + ``space_id`` до любых вычислений,
ранги с 1 и сырые скоры, ``scroll_by_parent`` в ``chunk_order`` с лимитом
``PARENT_MAX_CHUNKS``. Внешних зависимостей нет.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from bear.domain.dto import BranchHit, IndexStats, RetrievalScope
from bear.domain.entities import Chunk, CollectionSpec, SparseVector, VectorPoint
from bear.domain.errors import ConfigurationError, ValidationError
from bear.domain.retrieval import sanitize_score
from bear.domain.schema import (
    PARENT_MAX_CHUNKS,
    chunk_from_payload,
    validate_point,
    validate_sparse_vector,
    validate_vector,
)

__all__ = ["InMemoryVectorIndex"]

_AclTerms = tuple[str, str, str | None, int | None, str | None, tuple[str, ...]]


class InMemoryVectorIndex:
    """Детерминированный векторный индекс в памяти процесса."""

    def __init__(self, collection: str, spec: CollectionSpec) -> None:
        if not isinstance(collection, str) or not collection.strip():
            raise ConfigurationError("collection name must be a non-empty string")
        self._collection = collection
        self._spec = spec
        self._ensured = False
        self._points: dict[str, VectorPoint] = {}

    @property
    def collection(self) -> str:
        return self._collection

    async def ensure_collection(self, spec: CollectionSpec) -> None:
        """Идемпотентно фиксирует спецификацию и проверяет совместимость."""

        if self._ensured:
            if int(spec.dense_dimension) != int(self._spec.dense_dimension):
                raise ConfigurationError(
                    "in-memory collection dense dimension mismatch: "
                    f"expected {self._spec.dense_dimension}, "
                    f"got {spec.dense_dimension}"
                )
            if bool(spec.sparse) != bool(self._spec.sparse):
                raise ConfigurationError(
                    "in-memory collection sparse configuration mismatch: "
                    f"expected sparse={bool(self._spec.sparse)}"
                )
            if str(spec.distance).lower() != str(self._spec.distance).lower():
                raise ConfigurationError(
                    "in-memory collection distance mismatch: "
                    f"expected {self._spec.distance}, got {spec.distance}"
                )
        self._spec = spec
        self._ensured = True

    # ------------------------------------------------------------------
    # ACL
    # ------------------------------------------------------------------

    @staticmethod
    def _require_scope(scope: RetrievalScope) -> None:
        for name in ("tenant_id", "space_id"):
            value = getattr(scope, name, None)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(
                    f"RetrievalScope.{name} is required for every vector operation"
                )

    def _acl_terms(
        self,
        scope: RetrievalScope,
        *,
        document_id: UUID | None = None,
        version: int | None = None,
        parent_id: str | None = None,
    ) -> _AclTerms:
        """Обязательный ACL-скоуп; проверяется первой строкой операции."""

        self._require_scope(scope)
        if document_id is not None:
            if scope.document_id is not None and scope.document_id != document_id:
                raise ConfigurationError(
                    "scope.document_id conflicts with the requested document"
                )
            document_value: str | None = str(document_id)
        else:
            document_value = (
                None if scope.document_id is None else str(scope.document_id)
            )

        if version is not None:
            if (
                scope.document_version is not None
                and scope.document_version != version
            ):
                raise ConfigurationError(
                    "scope.document_version conflicts with the requested version"
                )
            version_value: int | None = int(version)
        else:
            version_value = scope.document_version

        if parent_id is not None:
            normalized_parent = str(parent_id).strip()
            if not normalized_parent:
                raise ValidationError("parent_id must be a non-empty string")
        else:
            normalized_parent = None

        return (
            str(scope.tenant_id),
            str(scope.space_id),
            document_value,
            version_value,
            normalized_parent,
            tuple(scope.block_types),
        )

    @staticmethod
    def _matches(payload: Mapping[str, Any], terms: _AclTerms) -> bool:
        tenant_id, space_id, document_id, version, parent_id, block_types = terms
        if str(payload.get("tenant_id")) != tenant_id:
            return False
        if str(payload.get("space_id")) != space_id:
            return False
        if document_id is not None and str(payload.get("document_id")) != document_id:
            return False
        if version is not None and int(payload.get("document_version", -1)) != version:
            return False
        if parent_id is not None and str(payload.get("parent_id")) != parent_id:
            return False
        return not (block_types and str(payload.get("block_type")) not in block_types)

    # ------------------------------------------------------------------
    # Запись/удаление
    # ------------------------------------------------------------------

    async def upsert(self, points: Sequence[VectorPoint]) -> int:
        materialized = tuple(points)
        if not materialized:
            return 0
        for point in materialized:
            validate_point(point, self._spec)
        for point in materialized:
            self._points[str(point.id)] = point
        return len(materialized)

    async def delete_by_document(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int | None,
    ) -> int:
        terms = self._acl_terms(scope, document_id=document_id, version=version)
        matched = [
            chunk_id
            for chunk_id, point in self._points.items()
            if self._matches(point.payload, terms)
        ]
        for chunk_id in matched:
            del self._points[chunk_id]
        return len(matched)

    # ------------------------------------------------------------------
    # Поиск
    # ------------------------------------------------------------------

    async def search_dense(
        self,
        vector: Sequence[float],
        scope: RetrievalScope,
        top_k: int,
    ) -> list[BranchHit]:
        terms = self._acl_terms(scope)
        query = validate_vector(
            vector, dimension=self._spec.dense_dimension, name="dense"
        )
        limit = self._limit(top_k)
        scored: list[tuple[float, str, VectorPoint]] = []
        for chunk_id, point in self._points.items():
            if not self._matches(point.payload, terms):
                continue
            scored.append((_cosine(query, point.dense), chunk_id, point))
        return self._hits(scored, limit)

    async def search_sparse(
        self,
        vector: SparseVector,
        scope: RetrievalScope,
        top_k: int,
    ) -> list[BranchHit]:
        terms = self._acl_terms(scope)
        if not self._spec.sparse:
            raise ConfigurationError("in-memory collection has no sparse vector")
        indices, values = validate_sparse_vector(vector.indices, vector.values)
        if not indices:
            return []
        limit = self._limit(top_k)
        query = dict(zip(indices, values, strict=True))
        scored: list[tuple[float, str, VectorPoint]] = []
        for chunk_id, point in self._points.items():
            if not self._matches(point.payload, terms):
                continue
            score = sum(
                query.get(index, 0.0) * value
                for index, value in zip(
                    point.sparse.indices, point.sparse.values, strict=True
                )
            )
            scored.append((score, chunk_id, point))
        return self._hits(scored, limit)

    @staticmethod
    def _limit(top_k: int) -> int:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValidationError("top_k must be a positive integer")
        return top_k

    @staticmethod
    def _hits(
        scored: Sequence[tuple[float, str, VectorPoint]],
        limit: int,
    ) -> list[BranchHit]:
        ordered = sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]
        return [
            BranchHit(
                chunk_id=chunk_id,
                rank=rank,
                score=sanitize_score(score) or 0.0,
                payload=dict(point.payload),
            )
            for rank, (score, chunk_id, point) in enumerate(ordered, start=1)
        ]

    async def scroll_by_parent(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        terms = self._acl_terms(
            scope, document_id=document_id, version=version, parent_id=parent_id
        )
        matched = [
            point for point in self._points.values() if self._matches(point.payload, terms)
        ]
        matched.sort(
            key=lambda point: (
                int(point.payload.get("chunk_order", 0)),
                int(point.payload.get("sequence", 0)),
                str(point.id),
            )
        )
        return [
            chunk_from_payload(str(point.id), dict(point.payload))
            for point in matched[:PARENT_MAX_CHUNKS]
        ]

    # ------------------------------------------------------------------
    # Статистика
    # ------------------------------------------------------------------

    async def stats(self, scope: RetrievalScope) -> IndexStats:
        terms = self._acl_terms(scope)
        points = sum(
            1 for point in self._points.values() if self._matches(point.payload, terms)
        )
        return IndexStats(
            collection=self._collection,
            points=points,
            dimension=int(self._spec.dense_dimension),
            sparse=bool(self._spec.sparse),
            distance=str(self._spec.distance),
            config_hash=self._spec.config_hash or None,
        )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity; нулевой вектор даёт 0.0 (без nan)."""

    if len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for left_value, right_value in zip(left, right, strict=True):
        dot += left_value * right_value
        left_norm += left_value * left_value
        right_norm += right_value * right_value
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    score = dot / (math.sqrt(left_norm) * math.sqrt(right_norm))
    return score if math.isfinite(score) else 0.0
