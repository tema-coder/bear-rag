"""``InMemoryVectorStore`` — реализация порта ``VectorStore`` без внешних БД.

Используется офлайн-тестами (``VECTOR_STORE=memory``, REQ-10) и служит
эталоном семантики для ``QdrantVectorStore`` (I3-T2): одинаковые фильтры,
одинаковый порядок выдачи, одинаковый клиентский RRF.

Инварианты:

* **иммутабельность (REQ-22)**: ``payload`` глубоко копируется на входе
  (``copy.deepcopy`` при ``upsert``) и на выходе (в каждом ``SearchHit``);
  вызывающий не может изменить состояние хранилища, а хранилище — объекты
  вызывающего;
* косинус считается stdlib-``math`` (numpy не нужен), нулевой вектор даёт
  ``0.0`` вместо ``ZeroDivisionError``;
* ``session_id`` обязателен и непуст (RISK-6, L-01 аудита I0): пустая строка
  → ``ConfigurationError``;
* ``delete`` возвращает **точное** число удалённых точек (в Qdrant для этого
  нужен ``count`` до ``delete``, §A.8).

Модуль зависит только от stdlib и ``core``: импорт не тянет ``torch``,
``numpy``, ``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Iterable, Protocol, Sequence
from uuid import UUID

from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import (
    IndexStats,
    RetrievalFilters,
    SearchHit,
    SparseVector,
    VectorPoint,
    VectorStore,
)
from rag_parser.infrastructure.vector_store.rrf import DEFAULT_RRF_K, fuse_rrf
from rag_parser.infrastructure.vector_store.schema import CollectionSpec, collection_spec

__all__ = ["InMemoryVectorStore"]


class _StoreSettings(Protocol):
    """Минимум настроек, нужный хранилищу (полный ``Settings`` тоже подходит).

    Так модуль не зависит от ``pydantic``/``core.config``: тесты передают
    любой объект с этими атрибутами.
    """

    EMBEDDING_DIM: int
    QDRANT_COLLECTION: str
    QDRANT_SPARSE_IDF: bool


@dataclass(frozen=True)
class _StoredPoint:
    """Внутренняя запись: входные данные уже скопированы и нормализованы."""

    id: UUID
    dense: tuple[float, ...]
    sparse: SparseVector
    payload: dict[str, Any]
    norm: float


def _check_filters(filters: RetrievalFilters) -> None:
    """Валидирует обязательный ``session_id`` (RISK-6)."""
    session_id = getattr(filters, "session_id", None)
    if not isinstance(session_id, str) or not session_id.strip():
        raise ConfigurationError(
            "RetrievalFilters.session_id is required and must be a non-empty "
            f"string; got {session_id!r}"
        )


def _matches(payload: dict[str, Any], filters: RetrievalFilters) -> bool:
    """Единая функция фильтрации точек (A.3): все поля — жёсткое равенство."""
    if payload.get("session_id") != filters.session_id:
        return False
    for key in ("tenant_id", "space_id", "document_id", "document_version"):
        expected = getattr(filters, key)
        if expected is not None and payload.get(key) != expected:
            return False
    if filters.block_types and payload.get("block_type") not in filters.block_types:
        return False
    return True


def _chunk_id(point: _StoredPoint) -> str:
    """``payload["chunk_id"]`` как ключ выдачи; фолбэк — id точки."""
    value = point.payload.get("chunk_id")
    return str(value) if value is not None else str(point.id)


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _cosine(
    left: Sequence[float],
    right: Sequence[float],
    left_norm: float,
    right_norm: float,
) -> float:
    """Косинус без numpy; нулевой вектор → ``0.0`` (без исключения)."""
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    value = dot / (left_norm * right_norm)
    # Плавающий шум может дать 1.0000000000000002 — держим диапазон [-1, 1],
    # как это делает Qdrant.
    return max(-1.0, min(1.0, value))


def _coerce_vector(vector: Sequence[float], dimension: int) -> tuple[float, ...]:
    """Копия запросного вектора + проверка размерности (ConfigurationError)."""
    values = tuple(float(value) for value in vector)
    if len(values) != dimension:
        raise ConfigurationError(
            f"dense vector dimension mismatch: expected {dimension}, got {len(values)}"
        )
    return values


def _sparse_query_map(sparse: SparseVector) -> dict[int, float]:
    """Индекс → вес запроса; повторный индекс суммируется (не мутируя вход)."""
    if len(sparse.indices) != len(sparse.values):
        raise ConfigurationError(
            "sparse vector is malformed: "
            f"{len(sparse.indices)} indices vs {len(sparse.values)} values"
        )
    query: dict[int, float] = {}
    for index, value in zip(sparse.indices, sparse.values):
        key = int(index)
        query[key] = query.get(key, 0.0) + float(value)
    return query


def _sparse_dot(query: dict[int, float], stored: SparseVector) -> float:
    """Скалярное произведение по общим индексам (только пересечение)."""
    total = 0.0
    for index, value in zip(stored.indices, stored.values):
        weight = query.get(int(index))
        if weight:
            total += weight * float(value)
    return total


def _dedupe_by_chunk_id(
    ranked: Iterable[tuple[_StoredPoint, float]],
    limit: int,
) -> list[tuple[_StoredPoint, float]]:
    """Оставляет первое (лучшее) вхождение каждого ``chunk_id`` и режет лимит.

    Вызывающий гарантирует ``limit > 0`` (иначе ветка не строится вовсе).
    """
    assert limit > 0, "limit must be positive: guarded by the caller"
    seen: set[str] = set()
    result: list[tuple[_StoredPoint, float]] = []
    for point, score in ranked:
        chunk_id = _chunk_id(point)
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        result.append((point, score))
        if len(result) >= limit:
            break
    return result


class InMemoryVectorStore(VectorStore):
    """Порт ``VectorStore`` на ``dict`` в памяти процесса.

    Размерность фиксируется при первом обращении (``ensure_collection`` или
    лениво из первого вызова метода) и берётся из ``settings.EMBEDDING_DIM``:
    последующая смена значения в том же объекте настроек даёт
    ``ConfigurationError`` при повторном ``ensure_collection`` — как рассинхрон
    схемы коллекции в Qdrant.
    """

    def __init__(self, settings: _StoreSettings) -> None:
        self._settings = settings
        self._collection = str(getattr(settings, "QDRANT_COLLECTION", "rag_memory"))
        self._sparse_idf = bool(getattr(settings, "QDRANT_SPARSE_IDF", False))
        self._spec: CollectionSpec | None = None
        self._points: dict[UUID, _StoredPoint] = {}

    # ------------------------------------------------------------------ #
    # Внутреннее: размерность / схема
    # ------------------------------------------------------------------ #
    def _settings_dimension(self) -> int:
        raw = getattr(self._settings, "EMBEDDING_DIM", None)
        try:
            dimension = int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"EMBEDDING_DIM must be an integer; got {raw!r}"
            ) from exc
        if dimension <= 0:
            raise ConfigurationError(
                f"EMBEDDING_DIM must be greater than 0; got {dimension}"
            )
        return dimension

    def _fix_dimension(self) -> CollectionSpec:
        """Инициализирует (или сверяет) схему коллекции.

        Raises:
            ConfigurationError: ``EMBEDDING_DIM`` изменился после фиксации.
        """
        dimension = self._settings_dimension()
        if self._spec is None:
            self._spec = collection_spec(dimension, sparse_idf=self._sparse_idf)
            return self._spec
        if self._spec.dimension != dimension:
            raise ConfigurationError(
                "collection is already initialized with dimension "
                f"{self._spec.dimension}; EMBEDDING_DIM={dimension} requires "
                "recreating the collection (drop the index and re-embed)"
            )
        return self._spec

    @property
    def dimension(self) -> int:
        """Зафиксированная размерность (инициализирует схему при первом чтении)."""
        return self._fix_dimension().dimension

    def _matching(self, filters: RetrievalFilters) -> list[_StoredPoint]:
        _check_filters(filters)
        return [point for point in self._points.values() if _matches(point.payload, filters)]

    def _rank_dense(
        self,
        query: tuple[float, ...],
        filters: RetrievalFilters,
        limit: int,
    ) -> list[tuple[_StoredPoint, float]]:
        if limit <= 0:
            return []
        query_norm = _norm(query)
        scored = [
            (point, _cosine(query, point.dense, query_norm, point.norm))
            for point in self._matching(filters)
        ]
        scored.sort(key=lambda item: (-item[1], _chunk_id(item[0]), str(item[0].id)))
        return _dedupe_by_chunk_id(scored, limit)

    def _rank_sparse(
        self,
        query: SparseVector,
        filters: RetrievalFilters,
        limit: int,
    ) -> list[tuple[_StoredPoint, float]]:
        weights = _sparse_query_map(query)
        # Пустой запрос (нет термов) — ветка пуста: dense-поиск продолжает работать.
        if not weights or limit <= 0:
            return []
        scored = [
            (point, _sparse_dot(weights, point.sparse))
            for point in self._matching(filters)
        ]
        # Нулевое пересечение — не совпадение: в лексической ветке такие точки
        # не должны получать RRF-вклад за «позицию».
        scored = [item for item in scored if item[1] > 0.0]
        scored.sort(key=lambda item: (-item[1], _chunk_id(item[0]), str(item[0].id)))
        return _dedupe_by_chunk_id(scored, limit)

    # ------------------------------------------------------------------ #
    # Порт VectorStore
    # ------------------------------------------------------------------ #
    def ensure_collection(self) -> None:
        """Идемпотентно фиксирует схему коллекции (dimension из ENV)."""
        self._fix_dimension()

    def upsert(self, points: Sequence[VectorPoint]) -> int:
        """Вставляет/обновляет точки по ``point.id``; возвращает число принятых.

        Дубликаты id внутри батча схлопываются (последний побеждает), поэтому
        счётчик равен числу уникальных id, а не длине последовательности.
        Входной payload глубоко копируется: последующая мутация словаря
        вызывающим хранилище не меняет.
        """
        dimension = self._fix_dimension().dimension
        prepared: dict[UUID, _StoredPoint] = {}
        for point in points:
            dense = tuple(float(value) for value in point.dense)
            if len(dense) != dimension:
                raise ConfigurationError(
                    f"dense vector dimension mismatch for point {point.id}: "
                    f"expected {dimension}, got {len(dense)}"
                )
            sparse = point.sparse
            if len(sparse.indices) != len(sparse.values):
                raise ConfigurationError(
                    f"sparse vector of point {point.id} is malformed: "
                    f"{len(sparse.indices)} indices vs {len(sparse.values)} values"
                )
            prepared[point.id] = _StoredPoint(
                id=point.id,
                dense=dense,
                sparse=SparseVector(
                    indices=tuple(int(index) for index in sparse.indices),
                    values=tuple(float(value) for value in sparse.values),
                ),
                payload=copy.deepcopy(dict(point.payload)),
                norm=_norm(dense),
            )
        self._points.update(prepared)
        return len(prepared)

    def delete(self, filters: RetrievalFilters) -> int:
        """Удаляет точки по фильтрам и возвращает точное число удалённых."""
        doomed = [point.id for point in self._matching(filters)]
        for point_id in doomed:
            del self._points[point_id]
        return len(doomed)

    def search(
        self,
        vector: Sequence[float],
        filters: RetrievalFilters,
        top_k: int,
    ) -> list[SearchHit]:
        """Dense-поиск top-k по косинусу."""
        _check_filters(filters)
        query = _coerce_vector(vector, self._fix_dimension().dimension)
        ranked = self._rank_dense(query, filters, top_k)
        return [
            SearchHit(
                chunk_id=_chunk_id(point),
                score=score,
                payload=copy.deepcopy(point.payload),
                dense_score=score,
            )
            for point, score in ranked
        ]

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> list[SearchHit]:
        """Dense top-prefetch + sparse top-prefetch, слитые клиентским RRF."""
        _check_filters(filters)
        query = _coerce_vector(dense, self._fix_dimension().dimension)
        if top_k <= 0:
            return []
        dense_ranked = self._rank_dense(query, filters, prefetch)
        sparse_ranked = self._rank_sparse(sparse, filters, prefetch)

        by_chunk_id: dict[str, _StoredPoint] = {}
        for point, _score in dense_ranked + sparse_ranked:
            by_chunk_id.setdefault(_chunk_id(point), point)

        fused = fuse_rrf(
            [(_chunk_id(point), score) for point, score in dense_ranked],
            [(_chunk_id(point), score) for point, score in sparse_ranked],
            top_k=top_k,
            rrf_k=rrf_k,
        )
        hits: list[SearchHit] = []
        for chunk_id, rrf_score, dense_score, sparse_score in fused:
            point = by_chunk_id.get(chunk_id)
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    score=rrf_score,
                    payload=copy.deepcopy(point.payload) if point else {},
                    dense_score=dense_score,
                    sparse_score=sparse_score,
                    rrf_score=rrf_score,
                )
            )
        return hits

    def stats(self, filters: RetrievalFilters) -> IndexStats:
        """Сводка по отфильтрованной части коллекции."""
        spec = self._fix_dimension()
        return IndexStats(
            collection=self._collection,
            points=len(self._matching(filters)),
            dimension=spec.dimension,
            sparse=True,
            distance=spec.distance,
        )
