"""Тесты ``InMemoryVectorStore`` (REQ-10) и общего контракта ``VectorStore``.

Класс :class:`TestInMemoryStore` наследует переиспользуемый миксин
:class:`rag_parser.tests.vector_store_contract.VectorStoreContract`: тот же
набор проверок в I3-T2 навесится на ``QdrantVectorStore``.

Ниже миксина — проверки, специфичные для памяти: фиксация размерности,
-numpy косинус на нулевом векторе, отказ от пустого ``session_id``,
обрезка ``prefetch``, тай-брейк по ``chunk_id``.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import RetrievalFilters, SparseVector, VectorPoint
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.tests.vector_store_contract import SESSION_ID, VectorStoreContract

DIMENSION = 8


def _settings(**overrides):
    """Stub-настройки: те же поля, что читает хранилище (без pydantic)."""
    values = {
        "EMBEDDING_DIM": DIMENSION,
        "QDRANT_COLLECTION": "rag_contract",
        "QDRANT_SPARSE_IDF": False,
        "RRF_K": 60,
        "SEARCH_PREFETCH_LIMIT": 50,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestInMemoryStore(VectorStoreContract):
    """Контракт порта ``VectorStore`` на in-memory реализации."""

    def make_store(self) -> InMemoryVectorStore:
        return InMemoryVectorStore(_settings())


class TestInMemoryStoreSpecifics:
    """Поведение, которое не входит в общий контракт (детали реализации)."""

    def _store(self, **overrides) -> InMemoryVectorStore:
        store = InMemoryVectorStore(_settings(**overrides))
        store.ensure_collection()
        return store

    @staticmethod
    def _vector(head: list[float] | None = None) -> tuple[float, ...]:
        values = [float(value) for value in (head or [])]
        return tuple(values + [0.0] * (DIMENSION - len(values)))

    @staticmethod
    def _filters(**overrides) -> RetrievalFilters:
        values = {"session_id": SESSION_ID}
        values.update(overrides)
        return RetrievalFilters(**values)

    def _point(
        self,
        *,
        dense: tuple[float, ...] | None = None,
        sparse: SparseVector | None = None,
        extra: dict | None = None,
        sequence: int = 0,
        session_id: str = SESSION_ID,
    ) -> VectorPoint:
        point_id = uuid4()
        payload = {
            "chunk_id": str(point_id),
            "document_id": "doc-a",
            "session_id": session_id,
            "sequence": sequence,
            "text": f"текст-{sequence}",
            "block_type": "text",
            "document_version": 1,
        }
        if extra:
            payload.update(extra)
        return VectorPoint(
            id=point_id,
            dense=dense if dense is not None else self._vector([1.0]),
            sparse=sparse if sparse is not None else SparseVector((97,), (1.0,)),
            payload=payload,
        )

    # --- схема / размерность ------------------------------------------- #
    def test_stats_reports_collection_and_dimension(self) -> None:
        store = self._store()

        stats = store.stats(self._filters())

        assert stats.collection == "rag_contract"
        assert stats.dimension == DIMENSION
        assert stats.sparse is True
        assert stats.distance == "Cosine"
        assert stats.points == 0

    def test_dimension_property_initializes_schema_lazily(self) -> None:
        store = InMemoryVectorStore(_settings())

        assert store.dimension == DIMENSION
        assert store.dimension == DIMENSION

    def test_ensure_collection_rejects_dimension_change(self) -> None:
        settings = _settings()
        store = InMemoryVectorStore(settings)
        store.ensure_collection()

        settings.EMBEDDING_DIM = DIMENSION + 1

        with pytest.raises(ConfigurationError, match="dimension"):
            store.ensure_collection()

    def test_invalid_embedding_dim_is_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError):
            InMemoryVectorStore(_settings(EMBEDDING_DIM=0)).ensure_collection()

    @pytest.mark.parametrize("raw", ["not-a-number", None])
    def test_non_integer_embedding_dim_is_configuration_error(self, raw) -> None:
        with pytest.raises(ConfigurationError, match="EMBEDDING_DIM"):
            InMemoryVectorStore(_settings(EMBEDDING_DIM=raw)).ensure_collection()

    def test_duplicate_chunk_id_yields_single_hit(self) -> None:
        """Разные id точек с одинаковым ``chunk_id`` не дублируют выдачу."""
        store = self._store()
        first = self._point(dense=self._vector([1.0]), extra={"chunk_id": "dup"})
        second = self._point(
            dense=self._vector([0.2, 1.0]), extra={"chunk_id": "dup"}
        )
        store.upsert([first, second])

        hits = store.search(self._vector([1.0]), self._filters(), top_k=5)

        assert [hit.chunk_id for hit in hits] == ["dup"]
        assert hits[0].payload["text"] == first.payload["text"]

    def test_upsert_rejects_wrong_dense_dimension_without_state_change(self) -> None:
        store = self._store()
        bad = VectorPoint(
            id=uuid4(),
            dense=(1.0, 0.0),
            sparse=SparseVector((97,), (1.0,)),
            payload={"chunk_id": "c-bad", "session_id": SESSION_ID},
        )

        with pytest.raises(ConfigurationError, match="dimension mismatch"):
            store.upsert([bad])

        assert store.stats(self._filters()).points == 0

    def test_search_rejects_wrong_query_dimension(self) -> None:
        store = self._store()

        with pytest.raises(ConfigurationError, match="dimension mismatch"):
            store.search((1.0, 0.0), self._filters(), top_k=5)

    def test_upsert_rejects_malformed_sparse_vector(self) -> None:
        store = self._store()
        point = VectorPoint(
            id=uuid4(),
            dense=self._vector([1.0]),
            sparse=SparseVector(indices=(1, 2), values=(1.0,)),
            payload={"chunk_id": "c", "session_id": SESSION_ID},
        )

        with pytest.raises(ConfigurationError, match="sparse"):
            store.upsert([point])

    def test_hybrid_rejects_malformed_sparse_query(self) -> None:
        store = self._store()

        with pytest.raises(ConfigurationError, match="sparse"):
            store.search_hybrid(
                self._vector([1.0]),
                SparseVector(indices=(1, 2), values=(1.0,)),
                self._filters(),
                top_k=5,
            )

    # --- upsert --------------------------------------------------------- #
    def test_duplicate_ids_in_one_batch_collapse(self) -> None:
        store = self._store()
        point = self._point()
        replacement = VectorPoint(
            id=point.id,
            dense=point.dense,
            sparse=point.sparse,
            payload={**point.payload, "text": "второй"},
        )

        assert store.upsert([point, replacement]) == 1
        assert store.stats(self._filters()).points == 1
        hits = store.search(self._vector([1.0]), self._filters(), top_k=5)
        assert hits[0].payload["text"] == "второй"

    def test_payload_without_chunk_id_falls_back_to_point_id(self) -> None:
        store = self._store()
        point = VectorPoint(
            id=uuid4(),
            dense=self._vector([1.0]),
            sparse=SparseVector((97,), (1.0,)),
            payload={"session_id": SESSION_ID, "text": "без chunk_id"},
        )
        store.upsert([point])

        hits = store.search(self._vector([1.0]), self._filters(), top_k=5)

        assert hits[0].chunk_id == str(point.id)

    # --- косинус без numpy ---------------------------------------------- #
    def test_zero_vector_scores_zero_without_division_error(self) -> None:
        store = self._store()
        zero = self._point(dense=self._vector(), sequence=0)
        normal = self._point(dense=self._vector([1.0]), sequence=1)
        store.upsert([zero, normal])

        hits = store.search(self._vector(), self._filters(), top_k=5)

        # Оба скора — 0.0 (нулевой вектор), без ZeroDivisionError; порядок при
        # равенстве определяется тай-брейком по chunk_id, поэтому сверяем набор.
        assert {hit.chunk_id for hit in hits} == {str(zero.id), str(normal.id)}
        assert [hit.score for hit in hits] == [0.0, 0.0]

    def test_search_tie_break_is_chunk_id_ascending(self) -> None:
        store = self._store()
        dense = self._vector([1.0])
        later = self._point(dense=dense, extra={"chunk_id": "zzz"}, sequence=0)
        earlier = self._point(dense=dense, extra={"chunk_id": "aaa"}, sequence=1)
        store.upsert([later, earlier])

        first = store.search(dense, self._filters(), top_k=5)
        second = store.search(dense, self._filters(), top_k=5)

        assert [hit.chunk_id for hit in first] == ["aaa", "zzz"]
        assert [hit.chunk_id for hit in first] == [hit.chunk_id for hit in second]

    # --- фильтры -------------------------------------------------------- #
    @pytest.mark.parametrize("session_id", ["", "   "])
    @pytest.mark.parametrize(
        "call",
        [
            lambda store, filters: store.search((1.0,) * DIMENSION, filters, 5),
            lambda store, filters: store.search_hybrid(
                (1.0,) * DIMENSION, SparseVector((97,), (1.0,)), filters, 5
            ),
            lambda store, filters: store.delete(filters),
            lambda store, filters: store.stats(filters),
        ],
        ids=["search", "search_hybrid", "delete", "stats"],
    )
    def test_empty_session_id_rejected(self, call, session_id: str) -> None:
        store = self._store()

        with pytest.raises(ConfigurationError, match="session_id"):
            call(store, RetrievalFilters(session_id=session_id))

    def test_filters_compare_tenant_space_version(self) -> None:
        store = self._store()
        point = self._point(
            extra={
                "tenant_id": "tenant-1",
                "space_id": "space-1",
                "document_version": 7,
            }
        )
        store.upsert([point])

        ok = self._filters(
            tenant_id="tenant-1",
            space_id="space-1",
            document_version=7,
            document_id="doc-a",
        )
        mismatch = self._filters(tenant_id="tenant-2")

        assert store.stats(ok).points == 1
        assert store.stats(mismatch).points == 0
        assert store.search(self._vector([1.0]), mismatch, top_k=5) == []

    def test_delete_ignores_other_sessions(self) -> None:
        store = self._store()
        mine = self._point(sequence=0)
        foreign = self._point(sequence=1, session_id="other-session")
        store.upsert([mine, foreign])

        removed = store.delete(RetrievalFilters(session_id="other-session"))

        assert removed == 1
        assert store.stats(self._filters()).points == 1
        assert store.stats(RetrievalFilters(session_id="other-session")).points == 0

    # --- hybrid --------------------------------------------------------- #
    def test_empty_sparse_query_falls_back_to_dense_branch(self) -> None:
        store = self._store()
        better = self._point(dense=self._vector([1.0]), sequence=0)
        worse = self._point(dense=self._vector([0.1, 1.0]), sequence=1)
        store.upsert([better, worse])

        hits = store.search_hybrid(
            self._vector([1.0]), SparseVector((), ()), self._filters(), top_k=5
        )

        assert [hit.chunk_id for hit in hits] == [str(better.id), str(worse.id)]
        assert all(hit.sparse_score == 0.0 for hit in hits)
        assert [hit.rrf_score for hit in hits] == [
            pytest.approx(1.0 / 61),
            pytest.approx(1.0 / 62),
        ]

    def test_prefetch_truncates_each_branch(self) -> None:
        store = self._store()
        best = self._point(dense=self._vector([1.0]), sequence=0)
        other = self._point(
            dense=self._vector([0.5, 0.5]),
            sparse=SparseVector((97,), (0.5,)),
            sequence=1,
        )
        store.upsert([best, other])

        hits = store.search_hybrid(
            self._vector([1.0]),
            SparseVector((97,), (1.0,)),
            self._filters(),
            top_k=10,
            prefetch=1,
        )

        assert [hit.chunk_id for hit in hits] == [str(best.id)]

    def test_non_overlapping_sparse_hit_is_not_in_sparse_branch(self) -> None:
        store = self._store()
        overlapping = self._point(
            dense=self._vector([0.1, 1.0]), sparse=SparseVector((97,), (1.0,))
        )
        no_overlap = self._point(
            dense=self._vector([0.05, 1.0]), sparse=SparseVector((98,), (1.0,))
        )
        store.upsert([no_overlap, overlapping])

        hits = store.search_hybrid(
            self._vector([1.0]),
            SparseVector((97,), (1.0,)),
            self._filters(),
            top_k=10,
            prefetch=10,
        )
        by_chunk = {hit.chunk_id: hit for hit in hits}

        assert by_chunk[str(overlapping.id)].sparse_score == pytest.approx(1.0)
        assert by_chunk[str(no_overlap.id)].sparse_score == 0.0
        # Только dense-вклад: ранг 1 или 2 в dense, в sparse ветки нет.
        assert by_chunk[str(no_overlap.id)].rrf_score == pytest.approx(1.0 / 62)

    def test_hybrid_respects_rrf_k(self) -> None:
        store = self._store()
        point = self._point(dense=self._vector([1.0]))
        store.upsert([point])
        query = self._vector([1.0])
        sparse = SparseVector((97,), (1.0,))

        hits_60 = store.search_hybrid(
            query, sparse, self._filters(), top_k=5, rrf_k=60
        )
        hits_10 = store.search_hybrid(
            query, sparse, self._filters(), top_k=5, rrf_k=10
        )

        assert hits_60[0].rrf_score == pytest.approx(2.0 / 61)
        assert hits_10[0].rrf_score == pytest.approx(2.0 / 11)

    def test_hybrid_top_k_limits_fused_result(self) -> None:
        store = self._store()
        points = [
            self._point(dense=self._vector([1.0 / (index + 1), 1.0]), sequence=index)
            for index in range(5)
        ]
        store.upsert(points)

        hits = store.search_hybrid(
            self._vector([1.0]),
            SparseVector((97,), (1.0,)),
            self._filters(),
            top_k=2,
            prefetch=10,
        )

        assert len(hits) == 2

    def test_hybrid_scores_match_branch_scores(self) -> None:
        store = self._store()
        point = self._point()
        store.upsert([point])
        query = self._vector([1.0])

        hit = store.search_hybrid(
            query, SparseVector((97,), (1.0,)), self._filters(), top_k=5
        )[0]

        assert hit.score == pytest.approx(hit.rrf_score)
        assert hit.dense_score == pytest.approx(1.0)
        assert hit.sparse_score == pytest.approx(1.0)
