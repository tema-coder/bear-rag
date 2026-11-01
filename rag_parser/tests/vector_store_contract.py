"""Переиспользуемый контракт-набор для реализаций порта ``VectorStore``.

Класс :class:`VectorStoreContract` — обычный миксин (имя не начинается с
``Test``, файл не начинается с ``test_``), поэтому pytest его не собирает.
Наследник в ``test_*.py`` реализует :meth:`make_store` и получает весь набор
проверок — тот же самый для ``InMemoryVectorStore`` (I3-T1) и
``QdrantVectorStore`` (I3-T2).

Набор намеренно не зависит от реализации:

* никаких импортов ``qdrant_client``/``InMemoryVectorStore`` — только порт
  ``rag_parser.core.ports``;
* нет pytest-фикстур внутри миксина: каждый тест сам создаёт хранилище через
  :meth:`make_store`;
* размерность берётся из ``stats()``, а не из настроек, — наследник волен
  выбирать ``EMBEDDING_DIM`` (8 для памяти, 1024 для реальной модели).

Payload каждой точки — полный набор ключей A.3: так Qdrant-реализация
проверяется на тех же данных, что и in-memory, включая payload-индексы.
"""

from __future__ import annotations

from typing import Any, Sequence
from uuid import UUID, uuid4

import pytest

from rag_parser.core.ports import (
    RetrievalFilters,
    SearchHit,
    SparseVector,
    VectorPoint,
    VectorStore,
)

SESSION_ID = "contract-session"
OTHER_SESSION_ID = "contract-session-other"
DOC_A = "doc-a"
DOC_B = "doc-b"


class VectorStoreContract:
    """Абстрактный набор проверок порта ``VectorStore``."""

    # ------------------------------------------------------------------ #
    # Точка расширения наследника
    # ------------------------------------------------------------------ #
    def make_store(self) -> VectorStore:
        """Возвращает новое пустое хранилище (реализует наследник)."""
        raise NotImplementedError(
            "override make_store() in the test subclass to return a VectorStore"
        )

    # ------------------------------------------------------------------ #
    # Хелперы (без фикстур pytest)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _vector(dimension: int, head: Sequence[float]) -> tuple[float, ...]:
        """Вектор нужной размерности: ``head`` + нули."""
        values = [float(value) for value in head]
        assert len(values) <= dimension, (len(values), dimension)
        return tuple(values + [0.0] * (dimension - len(values)))

    @staticmethod
    def _sparse(**weights: float) -> SparseVector:
        """Sparse-вектор из именованных «термов»: ``a=1.0, b=0.5``."""
        items = sorted(weights.items())
        return SparseVector(
            indices=tuple(ord(name[0]) for name, _ in items),
            values=tuple(value for _, value in items),
        )

    def _empty_store(self) -> VectorStore:
        store = self.make_store()
        store.ensure_collection()
        return store

    def _dimension(self, store: VectorStore) -> int:
        return store.stats(RetrievalFilters(session_id=SESSION_ID)).dimension

    @staticmethod
    def _point(
        point_id: UUID,
        dense: tuple[float, ...],
        sparse: SparseVector,
        *,
        session_id: str = SESSION_ID,
        document_id: str = DOC_A,
        block_type: str = "text",
        text: str = "текст",
        sequence: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> VectorPoint:
        """Точка с полным payload A.3 (все индексируемые ключи присутствуют)."""
        payload: dict[str, Any] = {
            "chunk_id": str(point_id),
            "document_id": document_id,
            "document_version": 1,
            "sequence": sequence,
            "session_id": session_id,
            "tenant_id": "tenant-1",
            "space_id": "space-1",
            "block_type": block_type,
            "parent_id": document_id,
            "breadcrumb": None,
            "chunk_order": sequence,
            "token_count": 3,
            "mime_type": None,
            "filename": "contract.txt",
            "text": text,
            "text_for_embedding": None,
        }
        if extra:
            payload.update(extra)
        return VectorPoint(id=point_id, dense=dense, sparse=sparse, payload=payload)

    # ------------------------------------------------------------------ #
    # 0. Порт
    # ------------------------------------------------------------------ #
    def test_store_implements_port(self) -> None:
        """Хранилище — наследник ``VectorStore`` (все абстрактные методы есть)."""
        assert isinstance(self.make_store(), VectorStore)

    # ------------------------------------------------------------------ #
    # 1. ensure_collection / stats на пустой коллекции
    # ------------------------------------------------------------------ #
    def test_ensure_collection_is_idempotent_and_empty(self) -> None:
        store = self.make_store()
        store.ensure_collection()
        store.ensure_collection()

        stats = store.stats(RetrievalFilters(session_id=SESSION_ID))

        assert stats.points == 0
        assert stats.dimension > 0
        assert stats.sparse is True
        assert stats.distance == "Cosine"
        assert isinstance(stats.collection, str) and stats.collection

    # ------------------------------------------------------------------ #
    # 2. upsert: счётчик, повтор тех же id, замена контента
    # ------------------------------------------------------------------ #
    def test_upsert_returns_accepted_count_and_is_idempotent(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        points = [
            self._point(
                uuid4(),
                self._vector(dimension, [1.0, 0.1 * index]),
                self._sparse(a=1.0),
                sequence=index,
            )
            for index in range(3)
        ]

        assert store.upsert(points) == 3
        assert store.stats(RetrievalFilters(session_id=SESSION_ID)).points == 3
        # Повторный upsert тех же id — замена, а не дубликаты.
        assert store.upsert(points) == 3
        assert store.stats(RetrievalFilters(session_id=SESSION_ID)).points == 3

    def test_upsert_same_id_replaces_payload(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        point_id = uuid4()
        dense = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)

        store.upsert(
            [self._point(point_id, dense, sparse, text="старый текст", sequence=0)]
        )
        store.upsert(
            [self._point(point_id, dense, sparse, text="новый текст", sequence=0)]
        )

        hits = store.search(dense, RetrievalFilters(session_id=SESSION_ID), top_k=10)
        assert len(hits) == 1
        assert hits[0].payload["text"] == "новый текст"
        assert store.stats(RetrievalFilters(session_id=SESSION_ID)).points == 1

    # ------------------------------------------------------------------ #
    # 3. search: порядок, лимит, payload, chunk_id
    # ------------------------------------------------------------------ #
    def test_search_returns_sorted_limited_hits(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        query = self._vector(dimension, [1.0, 0.0])
        points = [
            self._point(
                uuid4(),
                self._vector(dimension, [1.0, 0.0]),
                self._sparse(a=1.0),
                text="лучший",
                sequence=0,
            ),
            self._point(
                uuid4(),
                self._vector(dimension, [0.6, 0.8]),
                self._sparse(b=1.0),
                text="средний",
                sequence=1,
            ),
            self._point(
                uuid4(),
                self._vector(dimension, [0.0, 1.0]),
                self._sparse(c=1.0),
                text="худший",
                sequence=2,
            ),
        ]
        store.upsert(points)

        hits = store.search(query, RetrievalFilters(session_id=SESSION_ID), top_k=2)

        assert len(hits) == 2
        assert all(isinstance(hit, SearchHit) for hit in hits)
        assert hits[0].chunk_id == str(points[0].id)
        assert hits[0].score >= hits[1].score
        assert hits[0].payload["text"] == "лучший"
        assert hits[0].payload["chunk_id"] == hits[0].chunk_id
        assert hits[0].dense_score is not None

    # ------------------------------------------------------------------ #
    # 4. search_hybrid: RRF, три скора, детерминизм
    # ------------------------------------------------------------------ #
    def test_search_hybrid_scores_and_determinism(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        dense = self._vector(dimension, [1.0, 0.0])
        sparse = self._sparse(a=1.0, b=1.0)

        best = self._point(
            uuid4(),
            self._vector(dimension, [1.0, 0.0]),
            self._sparse(a=1.0, b=1.0),
            text="обе ветки",
            sequence=0,
        )
        dense_only = self._point(
            uuid4(),
            self._vector(dimension, [0.9, 0.1]),
            self._sparse(a=0.1),
            text="dense",
            sequence=1,
        )
        sparse_only = self._point(
            uuid4(),
            self._vector(dimension, [0.0, 1.0]),
            self._sparse(a=0.5, b=0.5),
            text="sparse",
            sequence=2,
        )
        store.upsert([best, dense_only, sparse_only])

        filters = RetrievalFilters(session_id=SESSION_ID)
        hits = store.search_hybrid(dense, sparse, filters, top_k=3, prefetch=10)
        repeated = store.search_hybrid(dense, sparse, filters, top_k=3, prefetch=10)

        assert hits, "hybrid-поиск не вернул ни одного хита"
        assert hits[0].chunk_id == str(best.id)
        for hit in hits:
            assert hit.dense_score is not None
            assert hit.sparse_score is not None
            assert hit.rrf_score is not None
            assert hit.score == pytest.approx(hit.rrf_score)
        rrf_scores = [hit.rrf_score for hit in hits]
        assert rrf_scores == sorted(rrf_scores, reverse=True)
        assert [hit.chunk_id for hit in hits] == [hit.chunk_id for hit in repeated]

    # ------------------------------------------------------------------ #
    # 5. delete: точный счётчик
    # ------------------------------------------------------------------ #
    def test_delete_returns_exact_count(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)

        def point(document_id: str, index: int) -> VectorPoint:
            return self._point(
                uuid4(),
                self._vector(dimension, [1.0, 0.01 * index]),
                self._sparse(a=1.0),
                document_id=document_id,
                sequence=index,
            )

        store.upsert([point(DOC_A, index) for index in range(3)])
        store.upsert([point(DOC_B, index) for index in range(2)])
        filters = RetrievalFilters(session_id=SESSION_ID)
        assert store.stats(filters).points == 5

        removed = store.delete(
            RetrievalFilters(session_id=SESSION_ID, document_id=DOC_A)
        )

        assert removed == 3
        assert store.stats(filters).points == 2
        assert (
            store.search(
                self._vector(dimension, [1.0]),
                RetrievalFilters(session_id=SESSION_ID, document_id=DOC_A),
                top_k=10,
            )
            == []
        )
        assert (
            store.delete(
                RetrievalFilters(session_id=SESSION_ID, document_id="no-such-doc")
            )
            == 0
        )

    # ------------------------------------------------------------------ #
    # 6. Фильтры: изоляция сессий и block_types
    # ------------------------------------------------------------------ #
    def test_filters_isolate_session_and_block_types(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)

        mine = self._point(uuid4(), vector, sparse, block_type="text", sequence=0)
        mine_table = self._point(
            uuid4(),
            self._vector(dimension, [0.5, 0.5]),
            self._sparse(b=1.0),
            block_type="table",
            sequence=1,
        )
        foreign = self._point(
            uuid4(),
            vector,
            sparse,
            session_id=OTHER_SESSION_ID,
            block_type="text",
            sequence=0,
        )
        store.upsert([mine, mine_table, foreign])

        my_filters = RetrievalFilters(session_id=SESSION_ID)
        dense_hits = store.search(vector, my_filters, top_k=10)
        hybrid_hits = store.search_hybrid(vector, sparse, my_filters, top_k=10)

        assert {hit.payload["session_id"] for hit in dense_hits} == {SESSION_ID}
        assert {hit.payload["session_id"] for hit in hybrid_hits} == {SESSION_ID}
        assert store.stats(my_filters).points == 2
        assert (
            store.stats(RetrievalFilters(session_id=OTHER_SESSION_ID)).points == 1
        )

        table_hits = store.search(
            vector,
            RetrievalFilters(session_id=SESSION_ID, block_types=("table",)),
            top_k=10,
        )
        assert [hit.chunk_id for hit in table_hits] == [str(mine_table.id)]
        assert len(table_hits) == 1

    # ------------------------------------------------------------------ #
    # 6b. Фильтр применяется ДО отсечения top_k
    # ------------------------------------------------------------------ #
    def test_filters_apply_before_top_k(self) -> None:
        """Фильтр сужает набор до лимита, а не отбрасывает уже выданное.

        Чужая сессия — самый близкий к запросу вектор: если реализация
        сначала берёт top-k, а потом фильтрует, легитимный хит вытесняется
        (или выдача пустеет). Ошибка ловится только ``top_k`` меньше числа
        точек, поэтому отдельный тест, а не расширение проверок фильтров.
        """
        store = self._empty_store()
        dimension = self._dimension(store)
        query = self._vector(dimension, [1.0, 0.0])

        foreign = self._point(
            uuid4(),
            query,
            self._sparse(a=1.0),
            session_id=OTHER_SESSION_ID,
            block_type="text",
            sequence=0,
        )
        table = self._point(
            uuid4(),
            self._vector(dimension, [0.9, 0.1]),
            self._sparse(a=2.0),
            block_type="table",
            sequence=1,
        )
        text = self._point(
            uuid4(),
            self._vector(dimension, [0.5, 1.0]),
            self._sparse(a=0.5),
            block_type="text",
            sequence=2,
        )
        store.upsert([foreign, table, text])

        mine = RetrievalFilters(session_id=SESSION_ID)
        assert [hit.chunk_id for hit in store.search(query, mine, top_k=1)] == [
            str(table.id)
        ]
        text_filters = RetrievalFilters(session_id=SESSION_ID, block_types=("text",))
        assert [hit.chunk_id for hit in store.search(query, text_filters, top_k=1)] == [
            str(text.id)
        ]
        hybrid = store.search_hybrid(
            query, self._sparse(a=1.0), mine, top_k=1, prefetch=10
        )
        assert [hit.chunk_id for hit in hybrid] == [str(table.id)]

    # ------------------------------------------------------------------ #
    # 7. Иммутабельность (REQ-22)
    # ------------------------------------------------------------------ #
    def test_store_does_not_alias_input_payload_or_hits(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        dense = self._vector(dimension, [1.0])
        point = self._point(
            uuid4(),
            dense,
            self._sparse(a=1.0),
            extra={"nested": {"tags": ["a"]}},
        )
        points = [point]

        store.upsert(points)

        # Мутация исходного payload (в т.ч. вложенного) не меняет хранилище.
        point.payload["text"] = "мутация"
        point.payload["nested"]["tags"].append("b")
        # Входная последовательность не пересобрана/не очищена хранилищем.
        assert len(points) == 1 and points[0] is point

        hits = store.search(dense, RetrievalFilters(session_id=SESSION_ID), top_k=10)
        assert hits[0].payload["text"] == "текст"
        assert hits[0].payload["nested"]["tags"] == ["a"]

        # Мутация payload из хита не меняет хранилище.
        hits[0].payload["text"] = "мутация хита"
        hits[0].payload["nested"]["tags"].append("c")
        again = store.search(dense, RetrievalFilters(session_id=SESSION_ID), top_k=10)
        assert again[0].payload["text"] == "текст"
        assert again[0].payload["nested"]["tags"] == ["a"]

    # ------------------------------------------------------------------ #
    # 8. Границы top_k
    # ------------------------------------------------------------------ #
    def test_top_k_bounds(self) -> None:
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)
        store.upsert(
            [
                self._point(uuid4(), vector, sparse, sequence=0),
                self._point(
                    uuid4(),
                    self._vector(dimension, [0.8, 0.2]),
                    self._sparse(a=0.5),
                    sequence=1,
                ),
            ]
        )
        filters = RetrievalFilters(session_id=SESSION_ID)

        assert store.search(vector, filters, top_k=0) == []
        assert store.search_hybrid(vector, sparse, filters, top_k=0) == []
        # Отрицательный лимит — не «всё вернуть» и не ошибка сервера Qdrant.
        assert store.search(vector, filters, top_k=-1) == []
        assert store.search_hybrid(vector, sparse, filters, top_k=-1) == []
        assert len(store.search(vector, filters, top_k=100)) == 2
        hybrid = store.search_hybrid(vector, sparse, filters, top_k=100, prefetch=100)
        assert len(hybrid) == 2
