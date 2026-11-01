"""Тесты ``SearchService`` (REQ-12, REQ-22, REQ-25, A.5, A.5.1).

Все проверки offline: fake-провайдеры (пишут журнал входов и считают вызовы)
+ ``InMemoryVectorStore`` с детерминированными dense/sparse точками + fake
реранкер. Ни сети, ни весов, ни Qdrant, ни Docker.

Группы (задача coder-I3-T5):

1. порядок с реранком: сортировка по ``rerank_score``, ``score`` == rerank;
2. порядок без реранка: RRD-порядок, ``score`` == ``rrf_score``, 0 вызовов;
3. ``rerank_candidates``: реранкер получает ровно N пассажей;
4. вход реранка: ``text_for_embedding or text``;
5. query-путь: ``embed_query`` + ``encode_query``, документные методы — нет;
6. тайминги: все поля заполнены, ``total_ms >= max``, ``rerank_ms == 0``;
7. пустая выдача: ``hits == ()`` без реранкера;
8. валидация: ``InvalidQueryError`` / ``ConfigurationError``;
9. clamp ``top_k``/``prefetch``/``rerank_candidates`` (R-4);
10. иммутабельность фильтров, payload и хитов;
11. детерминизм (тай-брейк ``chunk_id``) и источник ``score`` = ``rrf_score``
    независимо от того, что вернуло хранилище (группа добавлена tester-I3-T5).

Дополнительно (coder-I3-T5b/c): нефинитные лимиты, нефинитные/``None``
компонентные скоры (``json.dumps(..., allow_nan=False)``) и имя публичного
метода.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID, uuid5

import pytest

from rag_parser.application import SearchResult, SearchService, SearchTimings
from rag_parser.application.search import (
    MAX_QUERY_CHARS,
    RERANK_CANDIDATES_MAX,
    SEARCH_PREFETCH_MAX,
    SEARCH_TOP_K_MAX,
)
from rag_parser.core.errors import ConfigurationError, InvalidQueryError
from rag_parser.core.ports import (
    EmbeddingProvider,
    ModelInfo,
    Reranker,
    RetrievalFilters,
    SearchHit,
    SparseEncoder,
    SparseVector,
    VectorPoint,
)
from rag_parser.infrastructure.vector_store import InMemoryVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]

DIMENSION = 4
TENANT_ID = "00000000-0000-0000-0000-000000000001"
SPACE_ID = "00000000-0000-0000-0000-000000000002"
SESSION_ID = "session-1"
OTHER_SESSION_ID = "session-2"
QUERY = "гибридный поиск"
POINT_NAMESPACE = UUID("8a2d4c6e-1b3f-4a5c-9d7e-0f1a2b3c4d5e")

#: Dense-вектор запроса: ось X. Точки ранжируются по косинусу с ней.
QUERY_DENSE = (1.0, 0.0, 0.0, 0.0)
#: Sparse-вектор запроса: терм с индексом 1.
QUERY_SPARSE = SparseVector(indices=(1,), values=(1.0,))

HEAVY_MODULES = ("torch", "transformers", "numpy", "qdrant_client")


# --------------------------------------------------------------------------- #
# Настройки, fake-провайдеры, хранилище
# --------------------------------------------------------------------------- #


def _settings(**overrides: Any) -> SimpleNamespace:
    """Настройки как у ``Settings``, но без pydantic/``.env`` машины."""
    values: Dict[str, Any] = {
        "EMBEDDING_DIM": DIMENSION,
        "SEARCH_TOP_K": 10,
        "SEARCH_PREFETCH_LIMIT": 50,
        "RERANK_CANDIDATES": 50,
        "RRF_K": 60,
        "QDRANT_COLLECTION": "rag_test",
        "QDRANT_SPARSE_IDF": False,
        "DEFAULT_TENANT_ID": TENANT_ID,
        "DEFAULT_SPACE_ID": SPACE_ID,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeEmbeddingProvider(EmbeddingProvider):
    """Dense-провайдер: ``embed_query`` пишет журнал, документные — падают."""

    def __init__(self, vector: Sequence[float] = QUERY_DENSE) -> None:
        self._vector = list(vector)
        self.query_inputs: List[str] = []

    @property
    def dimension(self) -> int:
        return DIMENSION

    def embed(self, text: str) -> List[float]:  # pragma: no cover - guard
        raise AssertionError("document embed() must not be called by search")

    def embed_batch(  # pragma: no cover - guard
        self, texts: Sequence[str]
    ) -> List[List[float]]:
        raise AssertionError("document embed_batch() must not be called by search")

    def embed_query(self, text: str) -> List[float]:
        self.query_inputs.append(text)
        return list(self._vector)

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="fake",
            model_name="query-only",
            revision=None,
            dimension=DIMENSION,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )


class FakeSparseEncoder(SparseEncoder):
    """Sparse-энкодер: ``encode_query`` пишет журнал, документные — падают."""

    def __init__(self, vector: SparseVector = QUERY_SPARSE) -> None:
        self._vector = vector
        self.query_inputs: List[str] = []

    def encode(self, text: str) -> SparseVector:  # pragma: no cover - guard
        raise AssertionError("document encode() must not be called by search")

    def encode_batch(  # pragma: no cover - guard
        self, texts: Sequence[str]
    ) -> List[SparseVector]:
        raise AssertionError("document encode_batch() must not be called by search")

    def encode_query(self, text: str) -> SparseVector:
        self.query_inputs.append(text)
        return self._vector

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="sparse",
            provider="fake",
            model_name="query-only",
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=512,
            loaded=True,
        )


class RecordingReranker(Reranker):
    """Fake-реранкер: журнал входов + скоры из отображения «пассаж → скор»."""

    def __init__(self, scores: Optional[Mapping[str, float]] = None) -> None:
        self._scores = dict(scores) if scores is not None else {}
        self.calls: List[tuple[str, List[str]]] = []

    def rerank(self, query: str, passages: Sequence[str]) -> List[float]:
        batch = list(passages)
        self.calls.append((query, batch))
        return [float(self._scores.get(passage, 0.5)) for passage in batch]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="rerank",
            provider="fake",
            model_name="recording",
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=2048,
            loaded=True,
        )

    @property
    def passages_seen(self) -> List[str]:
        return [passage for _query, batch in self.calls for passage in batch]


class RecordingStore(InMemoryVectorStore):
    """``InMemoryVectorStore`` + журнал вызовов ``search_hybrid``."""

    def __init__(self, settings: SimpleNamespace) -> None:
        super().__init__(settings)
        self.hybrid_calls: List[Dict[str, Any]] = []

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = 60,
    ) -> List[SearchHit]:
        self.hybrid_calls.append(
            {
                "dense": tuple(dense),
                "sparse": sparse,
                "filters": filters,
                "top_k": top_k,
                "prefetch": prefetch,
                "rrf_k": rrf_k,
            }
        )
        return super().search_hybrid(
            dense, sparse, filters, top_k, prefetch=prefetch, rrf_k=rrf_k
        )


def _payload(
    chunk_id: str,
    *,
    text: str,
    text_for_embedding: Optional[str] = None,
    sequence: int = 0,
) -> Dict[str, Any]:
    """Payload A.3-минимум для ``InMemoryVectorStore.upsert``."""
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-1",
        "session_id": SESSION_ID,
        "tenant_id": TENANT_ID,
        "space_id": SPACE_ID,
        "sequence": sequence,
        "block_type": "text",
        "text": text,
        "text_for_embedding": text_for_embedding,
    }


def _point(
    chunk_id: str,
    *,
    dense: Sequence[float],
    sparse: SparseVector = SparseVector(indices=(), values=()),
    text: Optional[str] = None,
    text_for_embedding: Optional[str] = None,
    sequence: int = 0,
) -> VectorPoint:
    """Точка индекса с детерминированным id (uuid5 от ``chunk_id``)."""
    return VectorPoint(
        id=uuid5(POINT_NAMESPACE, chunk_id),
        dense=tuple(float(value) for value in dense),
        sparse=sparse,
        payload=_payload(
            chunk_id,
            text=text if text is not None else f"текст {chunk_id}",
            text_for_embedding=text_for_embedding,
            sequence=sequence,
        ),
    )


def _three_points() -> List[VectorPoint]:
    """Три точки: RRF-порядок ``a, c, b``, реранк-порядок ``b, c, a``."""
    return [
        _point(
            "a",
            dense=(1.0, 0.0, 0.0, 0.0),
            sparse=SparseVector(indices=(1,), values=(0.1,)),
        ),
        _point(
            "b",
            dense=(0.5, 0.5, 0.0, 0.0),
            sparse=SparseVector(indices=(1,), values=(0.2,)),
        ),
        _point(
            "c",
            dense=(0.1, 0.9, 0.0, 0.0),
            sparse=SparseVector(indices=(1,), values=(0.3,)),
        ),
    ]


def _fifty_points() -> List[VectorPoint]:
    """50 точек: dense-косин��с строго убывает, sparse-ветка пуста."""
    return [
        _point(
            f"p{index:02d}",
            dense=(1.0, index / 100.0, 0.0, 0.0),
            text=f"пассаж номер {index:02d}",
            sequence=index,
        )
        for index in range(50)
    ]


RERANK_SCORES = {"текст a": 0.2, "текст b": 0.9, "текст c": 0.5}

#: Сентинел «фильтры по умолчанию» (``None`` — валидный аргумент для проверки).
_DEFAULT_FILTERS: Any = object()


class Harness:
    """Собранный сервис + доступ к фейкам и журналу хранилища."""

    def __init__(
        self,
        *,
        points: Optional[Sequence[VectorPoint]] = None,
        settings: Optional[SimpleNamespace] = None,
        reranker: Optional[Reranker] = None,
        embedding: Optional[EmbeddingProvider] = None,
        sparse: Optional[SparseEncoder] = None,
        with_reranker: bool = True,
    ) -> None:
        self.settings = settings if settings is not None else _settings()
        self.embedding = (
            embedding if embedding is not None else FakeEmbeddingProvider()
        )
        self.sparse = sparse if sparse is not None else FakeSparseEncoder()
        self.reranker = reranker if reranker is not None else RecordingReranker()
        self.store = RecordingStore(self.settings)
        if points:
            self.store.upsert(points)
        self.service = SearchService(
            self.embedding,
            self.sparse,
            self.reranker if with_reranker else None,
            self.store,
            self.settings,
        )

    def search(
        self,
        *,
        query: str = QUERY,
        filters: Any = _DEFAULT_FILTERS,
        **kwargs: Any,
    ) -> SearchResult:
        if filters is _DEFAULT_FILTERS:
            filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        return self.service.execute(query, filters, **kwargs)


# --------------------------------------------------------------------------- #
# 1. Порядок с реранком
# --------------------------------------------------------------------------- #


class TestRerankOrder:
    """REQ-12: при реранке ``score`` = ``rerank_score``, сортировка desc."""

    def test_order_follows_rerank_scores(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )

        result = harness.search()

        assert [hit.chunk_id for hit in result.hits] == ["b", "c", "a"]
        assert [hit.score for hit in result.hits] == [0.9, 0.5, 0.2]
        for hit in result.hits:
            assert hit.score == hit.rerank_score
            assert hit.rrf_score is not None
        assert len(result.hits) <= result.top_k

    def test_order_differs_from_rrf(self) -> None:
        """Реранк действительно меняет порядок, а не повторяет RRF."""
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )
        rrf_only = harness.search(use_rerank=False)
        reranked = harness.search()

        assert [hit.chunk_id for hit in rrf_only.hits] != [
            hit.chunk_id for hit in reranked.hits
        ]

    def test_top_k_truncates_reranked_hits(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )

        result = harness.search(top_k=2)

        assert [hit.chunk_id for hit in result.hits] == ["b", "c"]
        assert result.top_k == 2


# --------------------------------------------------------------------------- #
# 2. Порядок без реранка
# --------------------------------------------------------------------------- #


class TestNoRerank:
    """REQ-25: ``use_rerank=False`` — RRF-порядок и ноль вызовов реранкера."""

    def test_order_and_score_equal_rrf(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        expected = harness.store.search_hybrid(
            QUERY_DENSE,
            QUERY_SPARSE,
            filters,
            top_k=50,
            prefetch=50,
            rrf_k=60,
        )

        result = harness.search(filters=filters, use_rerank=False)

        assert [hit.chunk_id for hit in result.hits] == [
            hit.chunk_id for hit in expected
        ]
        assert [hit.score for hit in result.hits] == [hit.rrf_score for hit in expected]
        assert all(hit.rerank_score is None for hit in result.hits)

    def test_reranker_not_called(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )

        result = harness.search(use_rerank=False)

        assert harness.reranker.calls == []
        assert result.use_rerank is False
        assert result.timings.rerank_ms == 0.0

    def test_without_reranker_object_uses_rrf(self) -> None:
        """``reranker is None`` — поиск работает, ``score`` = ``rrf_score``."""
        harness = Harness(points=_three_points(), with_reranker=False)

        result = harness.search()

        assert result.hits
        assert all(hit.rerank_score is None for hit in result.hits)
        assert all(hit.score == hit.rrf_score for hit in result.hits)
        assert result.timings.rerank_ms == 0.0


# --------------------------------------------------------------------------- #
# 3. rerank_candidates
# --------------------------------------------------------------------------- #


class TestRerankCandidates:
    """REQ-12: реранкер получает ровно ``rerank_candidates`` лучших хитов."""

    def test_only_n_candidates_are_reranked(self) -> None:
        harness = Harness(points=_fifty_points())

        result = harness.search(rerank_candidates=5, top_k=10)

        assert len(harness.reranker.calls) == 1
        assert len(harness.reranker.calls[0][1]) == 5
        assert result.rerank_candidates == 5
        assert len(result.hits) <= result.top_k

    def test_candidates_are_prefix_of_rrf_order(self) -> None:
        harness = Harness(points=_fifty_points())
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        expected = harness.store.search_hybrid(
            QUERY_DENSE, QUERY_SPARSE, filters, top_k=50, prefetch=50, rrf_k=60
        )

        harness.search(rerank_candidates=5, top_k=10)

        assert harness.reranker.passages_seen == [
            hit.payload["text"] for hit in expected[:5]
        ]


# --------------------------------------------------------------------------- #
# 4. Вход реранка
# --------------------------------------------------------------------------- #


class TestRerankInput:
    """A.5.1: реранкер получает ``payload["text_for_embedding"] or text``."""

    def test_enriched_preferred_over_raw(self) -> None:
        points = [
            _point(
                "enriched",
                dense=(1.0, 0.0, 0.0, 0.0),
                text="сырой текст",
                text_for_embedding="обогащённый текст",
            ),
            _point(
                "raw",
                dense=(0.5, 0.5, 0.0, 0.0),
                text="только сырой текст",
                text_for_embedding=None,
            ),
        ]
        harness = Harness(
            points=points,
            reranker=RecordingReranker(
                {"обогащённый текст": 0.9, "только сырой текст": 0.3}
            ),
        )

        result = harness.search()

        assert harness.reranker.passages_seen == [
            "обогащённый текст",
            "только сырой текст",
        ]
        scores = {hit.chunk_id: hit.rerank_score for hit in result.hits}
        assert scores == {"enriched": 0.9, "raw": 0.3}

    def test_score_length_mismatch_is_rejected(self) -> None:
        class ShortReranker(RecordingReranker):
            def rerank(self, query: str, passages: Sequence[str]) -> List[float]:
                return super().rerank(query, passages)[:1]

        harness = Harness(points=_three_points(), reranker=ShortReranker())

        with pytest.raises(ConfigurationError):
            harness.search()


# --------------------------------------------------------------------------- #
# 5. Query-путь
# --------------------------------------------------------------------------- #


class TestQueryPath:
    """A.5.1: только ``embed_query`` + ``encode_query``, без документных."""

    def test_query_methods_are_used_once(self) -> None:
        harness = Harness(points=_three_points())

        harness.search()

        assert harness.embedding.query_inputs == [QUERY]
        assert harness.sparse.query_inputs == [QUERY]
        assert harness.store.hybrid_calls[0]["dense"] == QUERY_DENSE
        assert harness.store.hybrid_calls[0]["sparse"] == QUERY_SPARSE


# --------------------------------------------------------------------------- #
# 6. Тайминги
# --------------------------------------------------------------------------- #


class TestTimings:
    """REQ-12: пять полей, все >= 0, ``total_ms >= max`` компонентов."""

    def test_all_fields_filled_and_non_negative(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )

        timings = harness.search().timings

        assert isinstance(timings, SearchTimings)
        values = [
            timings.embedding_ms,
            timings.sparse_ms,
            timings.search_ms,
            timings.rerank_ms,
            timings.total_ms,
        ]
        assert all(value >= 0.0 for value in values)
        assert timings.total_ms >= max(values[:4])

    def test_rerank_ms_is_zero_without_rerank(self) -> None:
        harness = Harness(points=_three_points())

        timings = harness.search(use_rerank=False).timings

        assert timings.rerank_ms == 0.0
        assert timings.total_ms >= max(
            timings.embedding_ms, timings.sparse_ms, timings.search_ms
        )


# --------------------------------------------------------------------------- #
# 7. Пустая выдача
# --------------------------------------------------------------------------- #


class TestEmptyResults:
    """Пустое хранилище — пустой tuple без исключения и без реранка."""

    def test_empty_store(self) -> None:
        harness = Harness(points=[])

        result = harness.search()

        assert result.hits == ()
        assert isinstance(result.hits, tuple)
        assert harness.reranker.calls == []
        assert result.timings.rerank_ms == 0.0

    def test_other_session_scope_is_empty(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search(
            filters=RetrievalFilters.scoped(OTHER_SESSION_ID, TENANT_ID, SPACE_ID)
        )

        assert result.hits == ()
        assert harness.reranker.calls == []


# --------------------------------------------------------------------------- #
# 8. Валидация
# --------------------------------------------------------------------------- #


class TestValidation:
    """REQ-12: запрос и скоуп проверяются до провайдеров и хранилища."""

    @pytest.mark.parametrize("query", ["", "   ", "\n\t "])
    def test_blank_query_rejected(self, query: str) -> None:
        harness = Harness(points=_three_points())

        with pytest.raises(InvalidQueryError):
            harness.search(query=query)
        assert harness.embedding.query_inputs == []
        assert harness.store.hybrid_calls == []

    def test_too_long_query_rejected(self) -> None:
        harness = Harness(points=_three_points())

        with pytest.raises(InvalidQueryError):
            harness.search(query="я" * (MAX_QUERY_CHARS + 1))
        assert harness.embedding.query_inputs == []

    def test_max_length_query_accepted(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search(query="я" * MAX_QUERY_CHARS)

        assert result.query == "я" * MAX_QUERY_CHARS

    def test_non_string_query_rejected(self) -> None:
        harness = Harness(points=_three_points())

        with pytest.raises(InvalidQueryError):
            harness.search(query=123)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "filters",
        [
            None,
            RetrievalFilters(session_id=SESSION_ID),
            RetrievalFilters(session_id=SESSION_ID, tenant_id=TENANT_ID),
            RetrievalFilters(session_id="", tenant_id=TENANT_ID, space_id=SPACE_ID),
            RetrievalFilters(session_id=SESSION_ID, tenant_id=TENANT_ID, space_id=" "),
        ],
    )
    def test_incomplete_scope_rejected(self, filters: Any) -> None:
        harness = Harness(points=_three_points())

        with pytest.raises(ConfigurationError):
            harness.search(filters=filters)
        assert harness.store.hybrid_calls == []
        assert harness.reranker.calls == []

    def test_non_integer_limit_rejected(self) -> None:
        harness = Harness(points=_three_points())

        with pytest.raises(ConfigurationError):
            harness.search(top_k="десять")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 9. Clamp (R-4)
# --------------------------------------------------------------------------- #


class TestClamp:
    """R-4: фактические значения в результате после clamp."""

    def test_top_k_is_capped(self) -> None:
        harness = Harness(points=_fifty_points())

        result = harness.search(top_k=10_000)

        assert result.top_k == SEARCH_TOP_K_MAX
        assert len(result.hits) <= SEARCH_TOP_K_MAX

    def test_zero_prefetch_is_raised_to_one(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search(prefetch=0)

        assert result.prefetch == 1
        assert harness.store.hybrid_calls[0]["prefetch"] == 1
        assert harness.store.hybrid_calls[0]["top_k"] == 1

    def test_prefetch_is_capped(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search(prefetch=10_000)

        assert result.prefetch == SEARCH_PREFETCH_MAX
        assert harness.store.hybrid_calls[0]["prefetch"] == SEARCH_PREFETCH_MAX

    def test_rerank_candidates_are_capped(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search(rerank_candidates=10_000)

        assert result.rerank_candidates == min(
            RERANK_CANDIDATES_MAX, SEARCH_TOP_K_MAX * 2
        )

    def test_negative_top_k_is_raised_to_one(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search(top_k=-5)

        assert result.top_k == 1
        assert len(result.hits) == 1

    def test_defaults_come_from_settings(self) -> None:
        settings = _settings(
            SEARCH_TOP_K=3,
            SEARCH_PREFETCH_LIMIT=7,
            RERANK_CANDIDATES=4,
        )
        harness = Harness(points=_fifty_points(), settings=settings)

        result = harness.search()

        assert result.top_k == 3
        assert result.prefetch == 7
        assert result.rerank_candidates == 4
        assert harness.store.hybrid_calls[0]["rrf_k"] == settings.RRF_K
        assert len(result.hits) == 3


# --------------------------------------------------------------------------- #
# 10. Иммутабельность
# --------------------------------------------------------------------------- #


class TestImmutability:
    """REQ-22: фильтры, payload хранилища и хиты не мутируются/не алиасятся."""

    def test_filters_and_payloads_are_untouched(self) -> None:
        points = _three_points()
        originals = [copy.deepcopy(point.payload) for point in points]
        harness = Harness(points=points)
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        filters_before = copy.deepcopy(filters)

        result = harness.search(filters=filters)

        assert result.hits
        assert filters == filters_before
        assert [point.payload for point in points] == originals
        stored = harness.store.search_hybrid(
            QUERY_DENSE,
            QUERY_SPARSE,
            filters,
            top_k=50,
            prefetch=50,
            rrf_k=60,
        )
        by_chunk = {hit.chunk_id: hit.payload for hit in stored}
        assert by_chunk == {payload["chunk_id"]: payload for payload in originals}

    def test_hits_are_tuple_and_do_not_share_payloads(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search()

        assert isinstance(result.hits, tuple)
        assert result.hits[0].payload is not result.hits[1].payload
        result.hits[0].payload["text"] = "mutated"
        assert result.hits[1].payload["text"] != "mutated"
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        stored = harness.store.search_hybrid(
            QUERY_DENSE,
            QUERY_SPARSE,
            filters,
            top_k=50,
            prefetch=50,
            rrf_k=60,
        )
        assert {hit.payload["text"] for hit in stored} == {"текст a", "текст b", "текст c"}

    def test_result_is_frozen(self) -> None:
        harness = Harness(points=_three_points())

        result = harness.search()

        with pytest.raises(dataclasses.FrozenInstanceError):
            result.top_k = 1  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# 11. Детерминизм и источник ``score`` (добавлено tester-I3-T5)
# --------------------------------------------------------------------------- #


class StaleScoreStore(RecordingStore):
    """Хранилище с «чужим» ``score``: проверяет, что сервис берёт ``rrf_score``.

    ``InMemoryVectorStore`` сам кладёт ``score=rrf_score``, поэтому без такого
    подкласса требование REQ-12 «``score`` = ``rrf_score`` без реранка» не
    проверяется: адаптер I3-T2 вправе вернуть score своей фузии/ветки
    (мутация ``hits = list(found)`` выживала до этого теста).
    """

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = 60,
    ) -> List[SearchHit]:
        hits = super().search_hybrid(
            dense, sparse, filters, top_k, prefetch=prefetch, rrf_k=rrf_k
        )
        return [dataclasses.replace(hit, score=-1.0) for hit in hits]


class TestDeterminismAndScoreSource:
    """REQ-12: тай-брейк ``chunk_id`` asc и ``score`` из ``rrf_score``."""

    def test_equal_rerank_scores_are_ordered_by_chunk_id(self) -> None:
        """Равные скоры реранкера → ``chunk_id`` по возрастанию (детерминизм).

        RRF-порядок этих точек — ``a, c, b``; при равных скорах порядок обязан
        стать ``a, b, c`` независимо от порядка, в котором их вернуло
        хранилище (Qdrant порядок при равных скорах не гарантирует).
        """
        harness = Harness(points=_three_points(), reranker=RecordingReranker({}))

        first = harness.search()
        second = harness.search()

        assert [hit.chunk_id for hit in first.hits] == ["a", "b", "c"]
        assert len({hit.score for hit in first.hits}) == 1
        assert [hit.chunk_id for hit in second.hits] == [
            hit.chunk_id for hit in first.hits
        ]

    def test_score_is_rrf_score_not_store_score(self) -> None:
        settings = _settings()
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
        expected = InMemoryVectorStore(settings)
        expected.upsert(_three_points())
        rrf_order = [
            hit.chunk_id
            for hit in expected.search_hybrid(
                QUERY_DENSE, QUERY_SPARSE, filters, top_k=50, prefetch=50, rrf_k=60
            )
        ]

        for reranker in (RecordingReranker(RERANK_SCORES), None):
            store = StaleScoreStore(settings)
            store.upsert(_three_points())
            service = SearchService(
                FakeEmbeddingProvider(),
                FakeSparseEncoder(),
                reranker,
                store,
                settings,
            )
            result = service.execute(QUERY, filters, use_rerank=False)

            assert [hit.chunk_id for hit in result.hits] == rrf_order
            assert all(hit.score == hit.rrf_score for hit in result.hits)
            assert all(hit.score != -1.0 for hit in result.hits)


class NonFiniteRrfStore(RecordingStore):
    """Хранилище с нефинитными ``rrf_score``: ``score`` хита обязан быть конечен."""

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = 60,
    ) -> List[SearchHit]:
        hits = super().search_hybrid(
            dense, sparse, filters, top_k, prefetch=prefetch, rrf_k=rrf_k
        )
        return [
            dataclasses.replace(hit, score=float("-inf"), rrf_score=float("inf"))
            for hit in hits
        ]


class FixedScoresReranker(RecordingReranker):
    """Реранкер, возвращающий заданный список скоров (включая ``nan``/``inf``)."""

    def __init__(self, scores: Sequence[float]) -> None:
        super().__init__()
        self._fixed = [float(score) for score in scores]

    def rerank(self, query: str, passages: Sequence[str]) -> List[float]:
        self.calls.append((query, list(passages)))
        return self._fixed[: len(passages)]


# --------------------------------------------------------------------------- #
# 12. Нефинитные лимиты (coder-I3-T5b)
# --------------------------------------------------------------------------- #


class TestNonFiniteLimits:
    """R-4: ``inf``/``nan``/``0``/отрицательные лимиты не роняют запрос."""

    @pytest.mark.parametrize(
        ("field", "value", "maximum"),
        [
            ("top_k", float("inf"), SEARCH_TOP_K_MAX),
            ("top_k", float("-inf"), 1),
            ("top_k", Decimal("Infinity"), SEARCH_TOP_K_MAX),
            ("top_k", Decimal("-Infinity"), 1),
            ("prefetch", float("inf"), SEARCH_PREFETCH_MAX),
            ("prefetch", float("-inf"), 1),
            ("rerank_candidates", float("inf"), min(RERANK_CANDIDATES_MAX, SEARCH_TOP_K_MAX * 2)),
            ("rerank_candidates", float("-inf"), 1),
        ],
    )
    def test_infinite_limits_are_safely_clamped(
        self, field: str, value: Any, maximum: int
    ) -> None:
        harness = Harness(points=_fifty_points())

        result = harness.search(**{field: value})

        actual = getattr(result, field)
        assert isinstance(actual, int)
        assert 1 <= actual <= maximum
        assert actual == maximum, f"{field}={value!r} должно дать потолок"
        assert len(result.hits) <= result.top_k
        for hit in result.hits:
            assert math.isfinite(hit.score)

    @pytest.mark.parametrize("field", ["top_k", "prefetch", "rerank_candidates"])
    def test_nan_limit_falls_back_to_settings(self, field: str) -> None:
        settings = _settings(
            SEARCH_TOP_K=3,
            SEARCH_PREFETCH_LIMIT=7,
            RERANK_CANDIDATES=4,
        )
        harness = Harness(points=_fifty_points(), settings=settings)

        result = harness.search(**{field: float("nan")})

        expected = {
            "top_k": 3,
            "prefetch": 7,
            "rerank_candidates": 4,
        }[field]
        assert getattr(result, field) == expected
        assert len(result.hits) <= result.top_k

    @pytest.mark.parametrize(
        ("field", "maximum"),
        [
            ("top_k", SEARCH_TOP_K_MAX),
            ("prefetch", SEARCH_PREFETCH_MAX),
            ("rerank_candidates", min(RERANK_CANDIDATES_MAX, SEARCH_TOP_K_MAX * 2)),
        ],
    )
    @pytest.mark.parametrize("value", [0, -5])
    def test_zero_and_negative_limits_are_raised_to_one(
        self, field: str, maximum: int, value: int
    ) -> None:
        harness = Harness(points=_fifty_points())

        result = harness.search(**{field: value})

        assert getattr(result, field) == 1
        assert 1 <= getattr(result, field) <= maximum
        assert len(result.hits) <= result.top_k


# --------------------------------------------------------------------------- #
# 13. Нефинитные скоры (coder-I3-T5b)
# --------------------------------------------------------------------------- #


class TestNonFiniteScores:
    """REQ-12: ``nan``/``inf`` от реранкера → ``0.0``, порядок детерминирован."""

    def test_non_finite_rerank_scores_become_zero(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=FixedScoresReranker(
                [float("nan"), 1.0, float("inf")]
            ),
        )

        result = harness.search()

        # RRF-порядок кандидатов — a, c, b; скоры реранкера: nan→0.0 (a),
        # 1.0 (c), inf→0.0 (b). Порядок: c, затем a и b по chunk_id.
        assert [hit.chunk_id for hit in result.hits] == ["c", "a", "b"]
        assert [hit.score for hit in result.hits] == [1.0, 0.0, 0.0]
        assert [hit.rerank_score for hit in result.hits] == [1.0, 0.0, 0.0]
        assert all(math.isfinite(hit.score) for hit in result.hits)
        assert all(hit.rrf_score is not None for hit in result.hits)

    def test_non_finite_scores_are_deterministic(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=FixedScoresReranker([float("nan"), float("-inf"), float("inf")]),
        )

        first = harness.search()
        second = harness.search()

        assert [hit.chunk_id for hit in first.hits] == ["a", "b", "c"]
        assert [hit.score for hit in first.hits] == [0.0, 0.0, 0.0]
        assert [hit.chunk_id for hit in second.hits] == [
            hit.chunk_id for hit in first.hits
        ]

    def test_non_numeric_rerank_score_is_rejected(self) -> None:
        class BrokenReranker(RecordingReranker):
            def rerank(self, query: str, passages: Sequence[str]) -> List[float]:
                return ["не число"] * len(passages)  # type: ignore[list-item]

        harness = Harness(points=_three_points(), reranker=BrokenReranker())

        with pytest.raises(ConfigurationError):
            harness.search()

    def test_non_finite_rrf_scores_are_clamped(self) -> None:
        settings = _settings()
        store = NonFiniteRrfStore(settings)
        store.upsert(_three_points())
        service = SearchService(
            FakeEmbeddingProvider(),
            FakeSparseEncoder(),
            None,
            store,
            settings,
        )

        result = service.search(
            QUERY,
            RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID),
            use_rerank=False,
        )

        assert [hit.chunk_id for hit in result.hits] == ["a", "b", "c"]
        assert all(hit.score == 0.0 for hit in result.hits)
        assert all(math.isfinite(hit.score) for hit in result.hits)


# --------------------------------------------------------------------------- #
# 14. Санитизация всех компонентных скоров хита (coder-I3-T5c)
# --------------------------------------------------------------------------- #

#: Четыре компонентных скора хита (``SearchHit``).
_COMPONENT_FIELDS = ("dense_score", "sparse_score", "rrf_score", "rerank_score")

#: Финитные значения по умолчанию: при подмене одного компонента остальные
#: обязаны остаться как есть (санитизация не должна их обнулять).
_FINITE_COMPONENTS: Dict[str, float] = {
    "dense_score": 0.75,
    "sparse_score": 0.5,
    "rrf_score": 0.03,
    "rerank_score": 0.25,
}


class ComponentScoresStore(RecordingStore):
    """Хранилище, подменяющее компоненты хитов заданными значениями.

    Сначала считается настоящий гибридный поиск (``InMemoryVectorStore``), а
    затем у каждого хита переопределяются компоненты — так проверяется, что
    сервис санирует то, что реально вернул адаптер (``nan``/``inf``/``None``),
    не полагаясь на «честные» скоры in-memory реализации.
    """

    def __init__(self, settings: SimpleNamespace, **scores: Any) -> None:
        super().__init__(settings)
        self._scores = dict(scores)
        #: Хиты ровно в том виде, в котором их получил сервис (для REQ-22).
        self.issued: List[SearchHit] = []

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = 60,
    ) -> List[SearchHit]:
        hits = super().search_hybrid(
            dense, sparse, filters, top_k, prefetch=prefetch, rrf_k=rrf_k
        )
        self.issued = [dataclasses.replace(hit, **self._scores) for hit in hits]
        return list(self.issued)


#: Короткие имена для читаемых вызовов ``_component_service``.
_COMPONENT_ALIASES: Dict[str, str] = {
    "dense": "dense_score",
    "sparse": "sparse_score",
    "rrf": "rrf_score",
    "rerank": "rerank_score",
}


def _component_service(
    *,
    reranker: Optional[Reranker] = None,
    **scores: Any,
) -> Tuple[SearchService, ComponentScoresStore]:
    """Сервис на ``ComponentScoresStore`` с подменёнными компонентами."""
    normalized = {
        _COMPONENT_ALIASES.get(key, key): value for key, value in scores.items()
    }
    settings = _settings()
    store = ComponentScoresStore(settings, **normalized)
    store.upsert(_three_points())
    service = SearchService(
        FakeEmbeddingProvider(),
        FakeSparseEncoder(),
        reranker,
        store,
        settings,
    )
    return service, store


def _scoped_filters() -> RetrievalFilters:
    return RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)


def _result_as_dict(result: SearchResult) -> Dict[str, Any]:
    """Сериализуемое представление результата (как отдал бы транспорт I4)."""
    return {
        "query": result.query,
        "top_k": result.top_k,
        "prefetch": result.prefetch,
        "rerank_candidates": result.rerank_candidates,
        "use_rerank": result.use_rerank,
        "timings": dataclasses.asdict(result.timings),
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "score": hit.score,
                "dense_score": hit.dense_score,
                "sparse_score": hit.sparse_score,
                "rrf_score": hit.rrf_score,
                "rerank_score": hit.rerank_score,
                "payload": hit.payload,
            }
            for hit in result.hits
        ],
    }


class TestComponentScoreSanitization:
    """REQ-12: ``nan``/``inf`` в любом компоненте → ``0.0``; ``None`` — ``None``."""

    def test_all_non_finite_components_become_zero(self) -> None:
        service, _store = _component_service(
            dense=float("nan"),
            sparse=float("inf"),
            rrf=float("-inf"),
            score=float("-inf"),
        )

        result = service.search(QUERY, _scoped_filters())

        assert result.hits, "хранилище должно вернуть хиты"
        for hit in result.hits:
            assert hit.dense_score == 0.0
            assert hit.sparse_score == 0.0
            assert hit.rrf_score == 0.0
            assert hit.rerank_score is None
            assert math.isfinite(hit.score)
            assert hit.score == 0.0
        assert [hit.chunk_id for hit in result.hits] == ["a", "b", "c"]
        json.dumps(_result_as_dict(result), allow_nan=False)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("dense_score", float("nan")),
            ("dense_score", float("-inf")),
            ("sparse_score", float("inf")),
            ("sparse_score", float("-inf")),
            ("rrf_score", float("nan")),
            ("rrf_score", float("-inf")),
            ("rerank_score", float("nan")),
            ("rerank_score", float("inf")),
        ],
    )
    def test_single_non_finite_component_is_sanitized(
        self, field: str, value: float
    ) -> None:
        """Каждый компонент санируется отдельно: остальные не обнуляются."""
        scores = {key: val for key, val in _FINITE_COMPONENTS.items() if key != field}
        scores[field] = value
        service, _store = _component_service(**scores)

        result = service.search(QUERY, _scoped_filters())

        assert result.hits
        for hit in result.hits:
            assert getattr(hit, field) == 0.0, f"{field} не санирован"
            for other in _COMPONENT_FIELDS:
                if other == field:
                    continue
                other_value = getattr(hit, other)
                if other_value is not None:
                    assert other_value != 0.0, f"{other} обнулён вместе с {field}"
            assert math.isfinite(hit.score)
        json.dumps(_result_as_dict(result), allow_nan=False)

    def test_none_components_stay_none(self) -> None:
        service, _store = _component_service(
            dense=None, sparse=None, rrf=None, rerank=None, score=0.25
        )

        result = service.search(QUERY, _scoped_filters())

        assert result.hits
        for hit in result.hits:
            assert hit.dense_score is None
            assert hit.sparse_score is None
            assert hit.rrf_score is None
            assert hit.rerank_score is None
            assert hit.score == 0.25
        assert [hit.chunk_id for hit in result.hits] == ["a", "b", "c"]
        json.dumps(_result_as_dict(result), allow_nan=False)

    def test_rerank_branch_sanitizes_other_components(self) -> None:
        """Реранк обнуляет ``nan``/``inf`` в остальных компонентах, ``score`` конечен."""
        service, _store = _component_service(
            reranker=FixedScoresReranker([float("nan"), 1.0, float("inf")]),
            dense=float("nan"),
            sparse=float("inf"),
            rrf=float("-inf"),
            score=float("inf"),
        )

        result = service.search(QUERY, _scoped_filters())

        # RRF-порядок кандидатов — a, c, b; скоры реранкера: nan→0.0 (a),
        # 1.0 (c), inf→0.0 (b). Порядок: c, затем a и b по chunk_id.
        assert [hit.chunk_id for hit in result.hits] == ["c", "a", "b"]
        assert [hit.rerank_score for hit in result.hits] == [1.0, 0.0, 0.0]
        for hit in result.hits:
            assert hit.dense_score == 0.0
            assert hit.sparse_score == 0.0
            assert hit.rrf_score == 0.0
            assert math.isfinite(hit.score)
        json.dumps(_result_as_dict(result), allow_nan=False)

    def test_non_numeric_component_is_rejected(self) -> None:
        service, _store = _component_service(dense="не число")

        with pytest.raises(ConfigurationError):
            service.search(QUERY, _scoped_filters())

    def test_store_hits_are_not_mutated(self) -> None:
        """REQ-22: санитизация не меняет объекты, отданные хранилищем."""
        service, store = _component_service(
            dense=float("nan"),
            sparse=float("inf"),
            rrf=float("-inf"),
            score=float("-inf"),
        )

        result = service.search(QUERY, _scoped_filters())

        assert store.issued, "хранилище должно вернуть хиты"
        for original in store.issued:
            assert math.isnan(original.dense_score)  # type: ignore[arg-type]
            assert original.sparse_score == float("inf")
            assert original.rrf_score == float("-inf")
            assert original.score == float("-inf")
        sanitized = {hit.chunk_id: hit for hit in result.hits}
        for original in store.issued:
            assert sanitized[original.chunk_id] is not original
            assert sanitized[original.chunk_id].payload is original.payload


# --------------------------------------------------------------------------- #
# 15. Имя метода по ТЗ (coder-I3-T5b)
# --------------------------------------------------------------------------- #


class TestPublicMethodName:
    """REQ-12: публичный вход — ``search``; ``execute`` — алиас."""

    def test_search_and_execute_are_equivalent(self) -> None:
        harness = Harness(
            points=_three_points(),
            reranker=RecordingReranker(RERANK_SCORES),
        )
        filters = RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)

        via_search = harness.service.search(QUERY, filters, top_k=2)
        via_execute = harness.service.execute(QUERY, filters, top_k=2)

        assert [(hit.chunk_id, hit.score) for hit in via_search.hits] == [
            (hit.chunk_id, hit.score) for hit in via_execute.hits
        ]
        assert via_search.hits == via_execute.hits
        for field in ("query", "top_k", "prefetch", "rerank_candidates", "use_rerank"):
            assert getattr(via_search, field) == getattr(via_execute, field)

    def test_execute_alias_forwards_all_arguments(self) -> None:
        harness = Harness(points=_fifty_points())

        result = harness.service.execute(
            QUERY,
            RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID),
            top_k=4,
            prefetch=11,
            rerank_candidates=6,
            use_rerank=False,
        )

        assert (result.top_k, result.prefetch, result.rerank_candidates) == (4, 11, 6)
        assert result.use_rerank is False
        assert harness.store.hybrid_calls[0]["prefetch"] == 11
        assert harness.reranker.calls == []
        assert len(result.hits) <= 4

    def test_search_is_documented_public_entry(self) -> None:
        assert callable(SearchService.search)
        assert SearchService.__doc__ is not None
        assert "search" in SearchService.__doc__
        assert SearchService.execute.__doc__ is not None
        assert "алиас" in SearchService.execute.__doc__.lower()


# --------------------------------------------------------------------------- #
# Архитектура: импорт без тяжёлых зависимостей
# --------------------------------------------------------------------------- #


def test_search_import_does_not_load_heavy_modules() -> None:
    """``import rag_parser.application.search`` без torch/transformers/qdrant/numpy."""
    code = (
        "import sys, rag_parser.application as a, "
        "rag_parser.application.search as s; "
        "print(','.join(m for m in %r if m in sys.modules))" % (HEAVY_MODULES,)
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == [], f"application import pulled: {loaded}"
