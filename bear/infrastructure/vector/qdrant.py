"""Qdrant-адаптер ``VectorIndex`` (REQ-B8, Приложения C/F ТЗ).

Поддерживает два режима:

- ``AsyncQdrantClient`` — продовый сервер;
- sync ``QdrantClient`` (local mode / ``:memory:``) — вызовы уходят в
  ``asyncio.to_thread`` (REQ-B8, H-6).

ACL-фильтр ``tenant_id`` + ``space_id`` строится до любого запроса к Qdrant;
неполный скоуп → ``ConfigurationError`` (REQ-R10). Ошибки транспорта
заворачиваются в ``VectorStoreUnavailableError`` без URL/ключей.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, QdrantClient, models

from bear.domain.dto import BranchHit, IndexStats, RetrievalScope
from bear.domain.entities import Chunk, CollectionSpec, SparseVector, VectorPoint
from bear.domain.errors import (
    ConfigurationError,
    ValidationError,
    VectorStoreUnavailableError,
)
from bear.domain.retrieval import sanitize_score
from bear.domain.schema import (
    PARENT_MAX_CHUNKS,
    PAYLOAD_INDEXES,
    chunk_from_payload,
    validate_point,
    validate_sparse_vector,
    validate_vector,
)

__all__ = ["UPSERT_BATCH_SIZE", "QdrantVectorIndex"]

UPSERT_BATCH_SIZE = 64
"""Размер батча upsert (Приложение C.2)."""

_DISTANCES: Mapping[str, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
    "manhattan": models.Distance.MANHATTAN,
}

_PAYLOAD_SCHEMA_TYPES: Mapping[str, models.PayloadSchemaType] = {
    "keyword": models.PayloadSchemaType.KEYWORD,
    "integer": models.PayloadSchemaType.INTEGER,
}
"""Qdrant-типы payload-индексов (Приложение C.2)."""


class QdrantVectorIndex:
    """Реализация порта ``VectorIndex`` поверх Qdrant."""

    def __init__(
        self,
        client: AsyncQdrantClient | QdrantClient,
        collection: str,
        spec: CollectionSpec,
    ) -> None:
        if not isinstance(collection, str) or not collection.strip():
            raise ConfigurationError("Qdrant collection name must be a non-empty string")
        self._client = client
        self._collection = collection
        self._spec = spec

    # ------------------------------------------------------------------
    # Ошибки/фильтры
    # ------------------------------------------------------------------

    @property
    def collection(self) -> str:
        return self._collection

    @property
    def spec(self) -> CollectionSpec:
        return self._spec

    def _is_local(self) -> bool:
        return not isinstance(self._client, AsyncQdrantClient)

    async def _invoke(self, name: str, /, *args: Any, **kwargs: Any) -> Any:
        """Вызывает метод клиента, не пропуская URL/ключи в текст ошибки."""

        method = getattr(self._client, name)
        try:
            if isinstance(self._client, AsyncQdrantClient):
                return await method(*args, **kwargs)
            return await asyncio.to_thread(method, *args, **kwargs)
        except (ConfigurationError, ValidationError):
            raise
        except Exception as exc:
            raise VectorStoreUnavailableError(
                f"Qdrant request failed ({type(exc).__name__})"
            ) from exc

    @staticmethod
    def _require_scope(scope: RetrievalScope) -> None:
        """Проверяет ACL-скоуп до обращения к Qdrant (REQ-R10)."""

        for name in ("tenant_id", "space_id"):
            value = getattr(scope, name, None)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(
                    f"RetrievalScope.{name} is required for every Qdrant operation"
                )

    def _acl_filter(
        self,
        scope: RetrievalScope,
        *,
        document_id: UUID | None = None,
        version: int | None = None,
        parent_id: str | None = None,
    ) -> models.Filter:
        """Строит обязательный ACL-фильтр (первая строка каждого запроса)."""

        self._require_scope(scope)

        if document_id is not None:
            if scope.document_id is not None and scope.document_id != document_id:
                raise ConfigurationError(
                    "scope.document_id conflicts with the requested document"
                )
            document_value: UUID | None = document_id
        else:
            document_value = scope.document_id

        if version is not None:
            if (
                scope.document_version is not None
                and scope.document_version != version
            ):
                raise ConfigurationError(
                    "scope.document_version conflicts with the requested version"
                )
            version_value: int | None = version
        else:
            version_value = scope.document_version

        conditions: list[Any] = [
            models.FieldCondition(
                key="tenant_id", match=models.MatchValue(value=str(scope.tenant_id))
            ),
            models.FieldCondition(
                key="space_id", match=models.MatchValue(value=str(scope.space_id))
            ),
        ]
        if document_value is not None:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=str(document_value)),
                )
            )
        if version_value is not None:
            conditions.append(
                models.FieldCondition(
                    key="document_version",
                    match=models.MatchValue(value=int(version_value)),
                )
            )
        if parent_id is not None:
            normalized_parent = str(parent_id).strip()
            if not normalized_parent:
                raise ValidationError("parent_id must be a non-empty string")
            conditions.append(
                models.FieldCondition(
                    key="parent_id", match=models.MatchValue(value=normalized_parent)
                )
            )
        if scope.block_types:
            conditions.append(
                models.FieldCondition(
                    key="block_type",
                    match=models.MatchAny(any=list(scope.block_types)),
                )
            )
        return models.Filter(must=conditions)

    # ------------------------------------------------------------------
    # Коллекция
    # ------------------------------------------------------------------

    def _distance(self, spec: CollectionSpec) -> models.Distance:
        try:
            return _DISTANCES[str(spec.distance).lower()]
        except KeyError as exc:
            raise ConfigurationError(
                f"unsupported Qdrant distance: {spec.distance!r}"
            ) from exc

    async def ensure_collection(self, spec: CollectionSpec) -> None:
        """Идемпотентно создаёт коллекцию и проверяет её совместимость."""

        exists = await self._invoke("collection_exists", self._collection)
        if not exists:
            # Dot product без IDF: сырые скоры спарс-ветки совпадают с
            # InMemory-бэкендом (C.2 допускает modifier=IDF опционально).
            sparse_config = (
                {"sparse": models.SparseVectorParams()}
                if spec.sparse
                else None
            )
            await self._invoke(
                "create_collection",
                self._collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=spec.dense_dimension,
                        distance=self._distance(spec),
                    )
                },
                sparse_vectors_config=sparse_config,
            )
            if not self._is_local():
                for field_name, field_type in PAYLOAD_INDEXES.items():
                    await self._invoke(
                        "create_payload_index",
                        self._collection,
                        field_name,
                        _PAYLOAD_SCHEMA_TYPES[field_type],
                    )
        else:
            info = await self._invoke("get_collection", self._collection)
            self._check_existing(info, spec)
        self._spec = spec

    @staticmethod
    def _check_existing(info: Any, spec: CollectionSpec) -> None:
        """Проверяет размерность dense и наличие sparse у коллекции."""

        params = getattr(getattr(info, "config", None), "params", None)
        vectors = getattr(params, "vectors", None)
        dense = vectors.get("dense") if isinstance(vectors, Mapping) else vectors
        if dense is None:
            raise ConfigurationError("Qdrant collection has no 'dense' vector")
        actual_dimension = getattr(dense, "size", None)
        if actual_dimension is not None and int(actual_dimension) != int(
            spec.dense_dimension
        ):
            raise ConfigurationError(
                "Qdrant collection dense dimension mismatch: "
                f"expected {spec.dense_dimension}, got {actual_dimension}"
            )
        actual_distance = getattr(dense, "distance", None)
        if actual_distance is not None and str(actual_distance).lower() != str(
            spec.distance
        ).lower():
            raise ConfigurationError(
                "Qdrant collection distance mismatch: "
                f"expected {spec.distance}, got {actual_distance}"
            )
        sparse_vectors = getattr(params, "sparse_vectors", None) or {}
        has_sparse = "sparse" in sparse_vectors
        if has_sparse != bool(spec.sparse):
            raise ConfigurationError(
                "Qdrant collection sparse vector configuration mismatch: "
                f"expected sparse={bool(spec.sparse)}"
            )

    # ------------------------------------------------------------------
    # Запись/удаление
    # ------------------------------------------------------------------

    async def upsert(self, points: Sequence[VectorPoint]) -> int:
        """Записывает точки батчами по 64 после полной валидации."""

        materialized = tuple(points)
        if not materialized:
            return 0
        for point in materialized:
            validate_point(point, self._spec)

        for start in range(0, len(materialized), UPSERT_BATCH_SIZE):
            batch = materialized[start : start + UPSERT_BATCH_SIZE]
            await self._invoke(
                "upsert",
                self._collection,
                points=[self._to_struct(point) for point in batch],
                wait=True,
            )
        return len(materialized)

    def _to_struct(self, point: VectorPoint) -> models.PointStruct:
        vector: dict[str, Any] = {"dense": list(point.dense)}
        if self._spec.sparse:
            vector["sparse"] = models.SparseVector(
                indices=list(point.sparse.indices),
                values=list(point.sparse.values),
            )
        return models.PointStruct(
            id=point.id,
            vector=vector,
            payload=dict(point.payload),
        )

    async def delete_by_document(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int | None,
    ) -> int:
        """Удаляет точки документа, возвращая exact-count до удаления."""

        query_filter = self._acl_filter(
            scope, document_id=document_id, version=version
        )
        result = await self._invoke(
            "count",
            self._collection,
            count_filter=query_filter,
            exact=True,
        )
        deleted = int(getattr(result, "count", 0))
        if deleted:
            await self._invoke(
                "delete",
                self._collection,
                points_selector=query_filter,
                wait=True,
            )
        return deleted

    # ------------------------------------------------------------------
    # Поиск
    # ------------------------------------------------------------------

    async def search_dense(
        self,
        vector: Sequence[float],
        scope: RetrievalScope,
        top_k: int,
    ) -> list[BranchHit]:
        """Dense ANN-поиск; ACL-фильтр строится первой строкой."""

        query_filter = self._acl_filter(scope)
        query_vector = validate_vector(
            vector, dimension=self._spec.dense_dimension, name="dense"
        )
        limit = self._limit(top_k)
        response = await self._invoke(
            "query_points",
            self._collection,
            query=list(query_vector),
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return self._branch_hits(getattr(response, "points", ()))

    async def search_sparse(
        self,
        vector: SparseVector,
        scope: RetrievalScope,
        top_k: int,
    ) -> list[BranchHit]:
        """Sparse ANN-поиск; ACL-фильтр строится первой строкой."""

        query_filter = self._acl_filter(scope)
        if not self._spec.sparse:
            raise ConfigurationError("Qdrant collection has no sparse vector")
        indices, values = validate_sparse_vector(vector.indices, vector.values)
        if not indices:
            return []
        limit = self._limit(top_k)
        response = await self._invoke(
            "query_points",
            self._collection,
            query=models.SparseVector(indices=list(indices), values=list(values)),
            using="sparse",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return self._branch_hits(getattr(response, "points", ()))

    @staticmethod
    def _limit(top_k: int) -> int:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValidationError("top_k must be a positive integer")
        return top_k

    @staticmethod
    def _branch_hits(points: Sequence[Any]) -> list[BranchHit]:
        """Дедуплицирует по ``chunk_id`` и проставляет ранги с 1."""

        hits: list[BranchHit] = []
        seen: set[str] = set()
        for point in points:
            payload = dict(getattr(point, "payload", None) or {})
            chunk_id = str(payload.get("chunk_id") or getattr(point, "id", ""))
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            hits.append(
                BranchHit(
                    chunk_id=chunk_id,
                    rank=len(hits) + 1,
                    score=sanitize_score(getattr(point, "score", 0.0)) or 0.0,
                    payload=payload,
                )
            )
        return hits

    async def scroll_by_parent(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        """Читает чанки родителя в ``chunk_order`` (лимит 200)."""

        query_filter = self._acl_filter(
            scope, document_id=document_id, version=version, parent_id=parent_id
        )
        records, _ = await self._invoke(
            "scroll",
            self._collection,
            scroll_filter=query_filter,
            limit=PARENT_MAX_CHUNKS,
            order_by=models.OrderBy(
                key="chunk_order", direction=models.Direction.ASC
            ),
            with_payload=True,
            with_vectors=False,
        )
        chunks = [
            chunk_from_payload(record.id, dict(record.payload or {}))
            for record in records
        ]
        chunks.sort(key=lambda chunk: (chunk.chunk_order, chunk.sequence, str(chunk.id)))
        return chunks[:PARENT_MAX_CHUNKS]

    # ------------------------------------------------------------------
    # Статистика
    # ------------------------------------------------------------------

    async def stats(self, scope: RetrievalScope) -> IndexStats:
        """Exact-count точек в ACL-скоупе и параметры коллекции."""

        query_filter = self._acl_filter(scope)
        result = await self._invoke(
            "count",
            self._collection,
            count_filter=query_filter,
            exact=True,
        )
        return IndexStats(
            collection=self._collection,
            points=int(getattr(result, "count", 0)),
            dimension=int(self._spec.dense_dimension),
            sparse=bool(self._spec.sparse),
            distance=str(self._spec.distance),
            config_hash=self._spec.config_hash or None,
        )
