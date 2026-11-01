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

from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import (
    RetrievalFilters,
    SearchHit,
    SparseVector,
    VectorPoint,
    VectorStore,
)

SESSION_ID = "contract-session"
OTHER_SESSION_ID = "contract-session-other"
TENANT_ID = "tenant-1"
OTHER_TENANT_ID = "tenant-2"
SPACE_ID = "space-1"
OTHER_SPACE_ID = "space-2"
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
        return store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).dimension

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
            "tenant_id": TENANT_ID,
            "space_id": SPACE_ID,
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

        stats = store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID))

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
        assert store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).points == 3
        # Повторный upsert тех же id — замена, а не дубликаты.
        assert store.upsert(points) == 3
        assert store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).points == 3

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

        hits = store.search(dense, RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID), top_k=10)
        assert len(hits) == 1
        assert hits[0].payload["text"] == "новый текст"
        assert store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).points == 1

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

        hits = store.search(query, RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID), top_k=2)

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

        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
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
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        assert store.stats(filters).points == 5

        removed = store.delete(
            RetrievalFilters.scoped(
                SESSION_ID, TENANT_ID, SPACE_ID, document_id=DOC_A
            )
        )

        assert removed == 3
        assert store.stats(filters).points == 2
        assert (
            store.search(
                self._vector(dimension, [1.0]),
                RetrievalFilters.scoped(
                    SESSION_ID, TENANT_ID, SPACE_ID, document_id=DOC_A
                ),
                top_k=10,
            )
            == []
        )
        assert (
            store.delete(
                RetrievalFilters.scoped(
                    SESSION_ID, TENANT_ID, SPACE_ID, document_id="no-such-doc"
                )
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

        my_filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        dense_hits = store.search(vector, my_filters, top_k=10)
        hybrid_hits = store.search_hybrid(vector, sparse, my_filters, top_k=10)

        assert {hit.payload["session_id"] for hit in dense_hits} == {SESSION_ID}
        assert {hit.payload["session_id"] for hit in hybrid_hits} == {SESSION_ID}
        assert store.stats(my_filters).points == 2
        assert (
            store.stats(RetrievalFilters.scoped(OTHER_SESSION_ID, TENANT_ID, SPACE_ID)).points == 1
        )

        table_hits = store.search(
            vector,
            RetrievalFilters.scoped(
                SESSION_ID, TENANT_ID, SPACE_ID, block_types=("table",)
            ),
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

        mine = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        assert [hit.chunk_id for hit in store.search(query, mine, top_k=1)] == [
            str(table.id)
        ]
        text_filters = RetrievalFilters.scoped(
            SESSION_ID, TENANT_ID, SPACE_ID, block_types=("text",)
        )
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

        hits = store.search(dense, RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID), top_k=10)
        assert hits[0].payload["text"] == "текст"
        assert hits[0].payload["nested"]["tags"] == ["a"]

        # Мутация payload из хита не меняет хранилище.
        hits[0].payload["text"] = "мутация хита"
        hits[0].payload["nested"]["tags"].append("c")
        again = store.search(dense, RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID), top_k=10)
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
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)

        assert store.search(vector, filters, top_k=0) == []
        assert store.search_hybrid(vector, sparse, filters, top_k=0) == []
        # Отрицательный лимит — не «всё вернуть» и не ошибка сервера Qdrant.
        assert store.search(vector, filters, top_k=-1) == []
        assert store.search_hybrid(vector, sparse, filters, top_k=-1) == []
        assert len(store.search(vector, filters, top_k=100)) == 2
        hybrid = store.search_hybrid(vector, sparse, filters, top_k=100, prefetch=100)
        assert len(hybrid) == 2

    # ------------------------------------------------------------------ #
    # 9. Обязательный скоуп tenant/space (M-01)
    # ------------------------------------------------------------------ #
    @pytest.mark.parametrize("method", ["search", "search_hybrid", "delete", "stats"])
    @pytest.mark.parametrize(
        ("filters", "field"),
        [
            pytest.param(
                RetrievalFilters(session_id=SESSION_ID),
                "tenant_id",
                id="missing-tenant-and-space",
            ),
            pytest.param(
                RetrievalFilters(session_id=SESSION_ID, tenant_id=TENANT_ID),
                "space_id",
                id="missing-space",
            ),
            pytest.param(
                RetrievalFilters(session_id=SESSION_ID, space_id=SPACE_ID),
                "tenant_id",
                id="missing-tenant",
            ),
            pytest.param(
                RetrievalFilters(session_id=SESSION_ID, tenant_id="", space_id=SPACE_ID),
                "tenant_id",
                id="empty-tenant",
            ),
            pytest.param(
                RetrievalFilters(
                    session_id=SESSION_ID, tenant_id=TENANT_ID, space_id="   "
                ),
                "space_id",
                id="blank-space",
            ),
        ],
    )
    def test_incomplete_scope_is_rejected_by_every_method(
        self, method: str, filters: RetrievalFilters, field: str
    ) -> None:
        """Фильтр без tenant/space — ``ConfigurationError`` во всех путях.

        Иначе поиск молча деградирует до session-scoped и выдаёт точки
        соседнего tenant/space внутри одной сессии (M-01).
        """
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)
        store.upsert([self._point(uuid4(), vector, sparse, sequence=0)])

        calls = {
            "search": lambda: store.search(vector, filters, top_k=5),
            "search_hybrid": lambda: store.search_hybrid(
                vector, sparse, filters, top_k=5
            ),
            "delete": lambda: store.delete(filters),
            "stats": lambda: store.stats(filters),
        }

        with pytest.raises(ConfigurationError, match=field):
            calls[method]()
        # Неполный фильтр не должен ничего удалить/изменить.
        assert store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).points == 1

    def test_filters_isolate_tenant_and_space_within_session(self) -> None:
        """В одной сессии tenant/space разграничивают выдачу (positive + negative)."""
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)

        mine = self._point(uuid4(), vector, sparse, sequence=0)
        other_tenant = self._point(
            uuid4(),
            vector,
            sparse,
            sequence=1,
            extra={"tenant_id": OTHER_TENANT_ID},
        )
        other_space = self._point(
            uuid4(),
            vector,
            sparse,
            sequence=2,
            extra={"space_id": OTHER_SPACE_ID},
        )
        store.upsert([mine, other_tenant, other_space])

        my_filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)

        assert [hit.chunk_id for hit in store.search(vector, my_filters, 10)] == [
            str(mine.id)
        ]
        assert [
            hit.chunk_id
            for hit in store.search_hybrid(vector, sparse, my_filters, top_k=10)
        ] == [str(mine.id)]
        assert store.stats(my_filters).points == 1
        assert [hit.payload["tenant_id"] for hit in store.search(vector, my_filters, 10)] == [
            TENANT_ID
        ]

        # Negative: соседний tenant той же сессии видит только свою точку.
        neighbour_tenant = RetrievalFilters.scoped(
            SESSION_ID, OTHER_TENANT_ID, SPACE_ID
        )
        assert [hit.chunk_id for hit in store.search(vector, neighbour_tenant, 10)] == [
            str(other_tenant.id)
        ]
        assert store.stats(neighbour_tenant).points == 1

        # Negative: соседний space того же tenant — только своя точка.
        neighbour_space = RetrievalFilters.scoped(
            SESSION_ID, TENANT_ID, OTHER_SPACE_ID
        )
        assert [hit.chunk_id for hit in store.search(vector, neighbour_space, 10)] == [
            str(other_space.id)
        ]

        # delete не смешивает tenant: удаляет ровно одну точку соседа.
        assert store.delete(neighbour_tenant) == 1
        assert store.stats(my_filters).points == 1
        assert store.stats(neighbour_space).points == 1

    # ------------------------------------------------------------------ #
    # 10. L-01: нефинитный запрос отвергается до ранжирования
    # ------------------------------------------------------------------ #
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_query_is_rejected(self, bad: float) -> None:
        """``nan``/``inf`` в запросе — ошибка, а не «лучший скор» для всех."""
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)
        store.upsert([self._point(uuid4(), vector, sparse, sequence=0)])
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        query = tuple([bad] + [0.0] * (dimension - 1))

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search(query, filters, top_k=5)
        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search_hybrid(query, sparse, filters, top_k=5)

    def test_non_finite_sparse_query_is_rejected(self) -> None:
        """Нефинитный sparse-вес запроса — ``ConfigurationError`` (L-01)."""
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        store.upsert(
            [self._point(uuid4(), vector, self._sparse(a=1.0), sequence=0)]
        )
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        broken = SparseVector(indices=(97,), values=(float("nan"),))

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search_hybrid(vector, broken, filters, top_k=5)

    # ------------------------------------------------------------------ #
    # 11. L-03: payload точки валидируется на записи
    # ------------------------------------------------------------------ #
    @pytest.mark.parametrize(
        "missing",
        ["chunk_id", "document_id", "session_id", "sequence", "text"],
    )
    def test_upsert_rejects_payload_without_required_keys(self, missing: str) -> None:
        """Payload без ключа A.3 не принимается, хранилище не меняется."""
        store = self._empty_store()
        dimension = self._dimension(store)
        point = self._point(
            uuid4(), self._vector(dimension, [1.0]), self._sparse(a=1.0)
        )
        payload = {
            key: value for key, value in point.payload.items() if key != missing
        }
        broken = VectorPoint(
            id=point.id, dense=point.dense, sparse=point.sparse, payload=payload
        )

        with pytest.raises(ConfigurationError, match=missing):
            store.upsert([broken])
        assert (
            store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).points
            == 0
        )

    @pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
    def test_upsert_rejects_blank_payload_session_id(self, blank: str) -> None:
        """``session_id`` в payload — непустая строка (иначе точка невидима)."""
        store = self._empty_store()
        dimension = self._dimension(store)
        point = self._point(
            uuid4(),
            self._vector(dimension, [1.0]),
            self._sparse(a=1.0),
            extra={"session_id": blank},
        )

        with pytest.raises(ConfigurationError, match="session_id"):
            store.upsert([point])
        assert (
            store.stats(RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)).points
            == 0
        )

    # ------------------------------------------------------------------ #
    # 12. L-04: дедупликация по payload["chunk_id"], а не по point.id
    # ------------------------------------------------------------------ #
    def test_search_dedupes_by_payload_chunk_id(self) -> None:
        """Две точки с разными id и одинаковым ``chunk_id`` → один хит."""
        store = self._empty_store()
        dimension = self._dimension(store)
        vector = self._vector(dimension, [1.0])
        sparse = self._sparse(a=1.0)
        best = self._point(
            uuid4(), vector, sparse, sequence=0, extra={"chunk_id": "same"}
        )
        duplicate = self._point(
            uuid4(),
            self._vector(dimension, [0.8, 0.2]),
            self._sparse(a=0.5),
            sequence=1,
            extra={"chunk_id": "same"},
        )
        store.upsert([best, duplicate])
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)

        dense_hits = store.search(vector, filters, top_k=10)
        hybrid_hits = store.search_hybrid(vector, sparse, filters, top_k=10)

        assert [hit.chunk_id for hit in dense_hits] == ["same"]
        assert [hit.chunk_id for hit in hybrid_hits] == ["same"]
        # Дедупликация — свойство выдачи, а не хранилища: обе точки сохранены.
        assert store.stats(filters).points == 2
