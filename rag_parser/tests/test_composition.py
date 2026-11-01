"""Тесты composition root (I4-T1) и HTTP-схем A.8 (REQ-13/16, F-2).

Composition root проверяется на stub-провайдерах и
:class:`InMemoryVectorStore`: без сети и без загрузки весов. Отдельный
подпроцесс проверяет, что импорт ``rag_parser.api.composition`` не тянет
``torch``/``transformers``/``numpy``/``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest
from pydantic import ValidationError

from rag_parser.api import composition
from rag_parser.api.schemas import (
    INDEX_QUERY_MAX_CHARS,
    DeleteResponse,
    ErrorResponse,
    IndexRequest,
    IndexResponse,
    ModelInfoResponse,
    ModelsResponse,
    SearchHitResponse,
    SearchRequest,
    SearchResponse,
    SearchTimingsResponse,
    VectorStoreStatus,
)
from rag_parser.application.dto import IndexResult, SearchResult, SearchTimings
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import SearchHit
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import (
    InMemoryVectorStore,
    build_vector_store,
)

HEAVY_MODULES = ("torch", "transformers", "numpy", "qdrant_client")
REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Composition root
# --------------------------------------------------------------------------- #


class _SpyStore(InMemoryVectorStore):
    """``InMemoryVectorStore`` со счётчиком вызовов ``ensure_collection`` (F-2)."""

    def __init__(self, settings_obj: Any) -> None:
        super().__init__(settings_obj)
        self.ensure_calls = 0

    def ensure_collection(self) -> None:
        self.ensure_calls += 1
        super().ensure_collection()


@pytest.fixture(autouse=True)
def _clean_singleton():
    """Каждый тест модуля начинает и заканчивает с пустым синглтоном."""
    composition.reset_services()
    yield
    composition.reset_services()


@pytest.fixture
def stubs(monkeypatch):
    """Подменяет фабрики composition root-а stub-реализациями без весов."""
    store = _SpyStore(settings)
    embedding = StubEmbeddingProvider(settings)
    sparse = StubSparseEncoder(settings)
    reranker = StubReranker(settings)

    monkeypatch.setattr(composition, "build_embedding_provider", lambda: embedding)
    monkeypatch.setattr(composition, "build_sparse_encoder", lambda _settings: sparse)
    monkeypatch.setattr(composition, "build_reranker", lambda: reranker)
    monkeypatch.setattr(composition, "build_vector_store", lambda _settings: store)
    return SimpleNamespace(
        store=store,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
    )


class TestGetServices:
    """Ленивый потокобезопасный синглтон и единственная точка ``ensure_collection``."""

    def test_repeated_calls_return_same_object(self, stubs):
        assert composition.get_services() is composition.get_services()

    def test_wires_pipeline_services(self, stubs):
        services = composition.get_services()
        assert isinstance(services, composition.PipelineServices)
        assert services.settings is settings
        assert services.embedding is stubs.embedding
        assert services.sparse is stubs.sparse
        assert services.reranker is stubs.reranker
        assert services.store is stubs.store
        assert isinstance(services.indexer, IndexDocumentService)
        assert isinstance(services.searcher, SearchService)

    def test_ensure_collection_called_exactly_once_for_singleton(self, stubs):
        composition.get_services()
        composition.get_services()
        composition.get_services()
        assert stubs.store.ensure_calls == 1

    def test_reset_services_rebuilds_graph(self, stubs):
        first = composition.get_services()
        composition.reset_services()
        second = composition.get_services()
        assert second is not first
        # Пересборка снова инициализирует схему коллекции — ровно один раз.
        assert stubs.store.ensure_calls == 2

    def test_concurrent_first_call_builds_once(self, stubs):
        count = 8
        barrier = threading.Barrier(count)
        results = []

        def worker() -> None:
            barrier.wait()
            results.append(composition.get_services())

        threads = [threading.Thread(target=worker) for _ in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(results) == count
        assert len({id(item) for item in results}) == 1
        assert stubs.store.ensure_calls == 1

    def test_failed_build_is_not_cached(self, monkeypatch):
        attempts = []

        def failing_provider() -> Any:
            attempts.append(1)
            raise ConfigurationError("provider is not configured")

        monkeypatch.setattr(composition, "build_embedding_provider", failing_provider)
        for _ in range(2):
            with pytest.raises(ConfigurationError):
                composition.get_services()
        assert len(attempts) == 2
        assert composition._services is None


class TestImportLaziness:
    """Импорт composition root-а не тянет тяжёлые зависимости (TECH-9, REQ-24)."""

    def test_import_does_not_pull_heavy_dependencies(self):
        code = (
            "import sys\n"
            "import rag_parser.api.composition as composition\n"
            "heavy = [name for name in %r if name in sys.modules]\n"
            "if heavy:\n"
            "    raise SystemExit('heavy modules imported: ' + ', '.join(heavy))\n"
            "if composition._services is not None:\n"
            "    raise SystemExit('services were built during import')\n"
        ) % (HEAVY_MODULES,)
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout

    def test_vector_store_package_import_does_not_build_settings(self):
        """Импорт пакета хранилища не создаёт ``Settings()`` и не падает на ENV.

        Регрессия: модульный импорт ``core.config.settings`` в фабрике ломал
        health-check, который импортирует схему коллекции до разбора ENV.
        """
        code = (
            "import sys\n"
            "import rag_parser.infrastructure.vector_store as store\n"
            "if 'rag_parser.core.config' in sys.modules:\n"
            "    raise SystemExit('Settings is built during package import')\n"
            "if not callable(store.build_vector_store):\n"
            "    raise SystemExit('build_vector_store is not exported')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "QDRANT_TIMEOUT_S": "not-a-number-XYZZY"},
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout


# --------------------------------------------------------------------------- #
# build_vector_store
# --------------------------------------------------------------------------- #


def _memory_settings(**overrides: Any) -> SimpleNamespace:
    """Объект настроек без ``VECTOR_STORE`` — проверяет getattr-дефолт."""
    values: Dict[str, Any] = {
        "EMBEDDING_DIM": 8,
        "QDRANT_COLLECTION": "composition_test",
        "QDRANT_SPARSE_IDF": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestBuildVectorStore:
    """Выбор бэкенда по ``VECTOR_STORE``: memory по умолчанию, без fallback."""

    def test_defaults_to_memory_without_setting(self):
        store = build_vector_store(_memory_settings())
        assert isinstance(store, InMemoryVectorStore)

    def test_memory_from_global_settings(self, monkeypatch):
        monkeypatch.setattr(settings, "VECTOR_STORE", "memory")
        assert isinstance(build_vector_store(), InMemoryVectorStore)

    def test_explicit_settings_win_over_global(self, monkeypatch):
        monkeypatch.setattr(settings, "VECTOR_STORE", "qdrant")
        store = build_vector_store(_memory_settings(VECTOR_STORE="memory"))
        assert isinstance(store, InMemoryVectorStore)
        assert store.dimension == 8

    def test_qdrant_local_mode_builds_qdrant_store(self, monkeypatch):
        """``VECTOR_STORE=qdrant`` + ``QDRANT_MODE=local`` → реальный адаптер.

        Docker/сеть не нужны: клиент local-mode. ``ensure_collection`` здесь
        **не** вызывается (F-2: только composition root).
        """
        from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

        monkeypatch.setattr(settings, "VECTOR_STORE", "qdrant")
        store = build_vector_store(
            _memory_settings(
                VECTOR_STORE="qdrant",
                QDRANT_MODE="local",
                QDRANT_LOCAL_PATH="",
            )
        )
        assert isinstance(store, QdrantVectorStore)
        assert store.dimension == 8

    @pytest.mark.parametrize("value", ["nonsense", "", "Memory", "redis"])
    def test_unknown_value_is_rejected_without_fallback(self, value, monkeypatch):
        monkeypatch.setattr(settings, "VECTOR_STORE", value)
        with pytest.raises(ConfigurationError) as excinfo:
            build_vector_store()
        assert "unknown VECTOR_STORE" in str(excinfo.value)

    def test_exported_from_package(self):
        from rag_parser.infrastructure.vector_store import (
            build_vector_store as exported,
        )

        assert exported is build_vector_store


# --------------------------------------------------------------------------- #
# Схемы A.8
# --------------------------------------------------------------------------- #


def _hit(
    *,
    payload: Dict[str, Any] | None = None,
    chunk_id: str = "chunk-1",
    score: float = 0.5,
) -> SearchHit:
    if payload is None:
        payload = {
            "text": "0123456789",
            "document_id": "doc-1",
            "block_type": "table",
            "breadcrumb": "Раздел > Пункт",
        }
    return SearchHit(
        chunk_id=chunk_id,
        score=score,
        payload=payload,
        dense_score=0.1,
        sparse_score=0.2,
        rrf_score=0.3,
        rerank_score=score,
    )


def _timings() -> SearchTimingsResponse:
    return SearchTimingsResponse(
        embedding_ms=1.0,
        sparse_ms=2.0,
        search_ms=3.0,
        rerank_ms=4.0,
        total_ms=10.0,
    )


def _index_result() -> IndexResult:
    return IndexResult(
        document_id="doc-1",
        session_id="session-1",
        collection="rag_test",
        indexed=3,
        deleted=1,
        embedded_batches=1,
        sparse_batches=2,
        duration_ms=12.5,
    )


def _search_result() -> SearchResult:
    return SearchResult(
        query="запрос",
        hits=(_hit(),),
        timings=SearchTimings(
            embedding_ms=1.0,
            sparse_ms=2.0,
            search_ms=3.0,
            rerank_ms=4.0,
            total_ms=10.0,
        ),
        top_k=10,
        prefetch=50,
        rerank_candidates=50,
        use_rerank=True,
    )


def _model_info() -> ModelInfoResponse:
    return ModelInfoResponse(
        role="dense",
        provider="stub",
        model_name="stub",
        device="cpu",
        dtype="float32",
        loaded=False,
    )


def _store_status(connected: bool = True) -> VectorStoreStatus:
    return VectorStoreStatus(
        collection="rag_test", connected=connected, points=0
    )


MINIMAL_MODELS = {
    IndexRequest: {},
    IndexResponse: {
        "document_id": "doc-1",
        "session_id": "session-1",
        "collection": "rag_test",
        "indexed": 1,
        "deleted": 0,
        "embedded_batches": 1,
        "sparse_batches": 1,
        "duration_ms": 1.0,
    },
    SearchRequest: {"query": "запрос"},
    SearchHitResponse: {"chunk_id": "chunk-1", "score": 0.5, "text": "текст"},
    SearchTimingsResponse: {
        "embedding_ms": 0.0,
        "sparse_ms": 0.0,
        "search_ms": 0.0,
        "rerank_ms": 0.0,
        "total_ms": 0.0,
    },
    SearchResponse: {
        "query": "запрос",
        "hits": [],
        "timings": _timings(),
        "top_k": 10,
        "prefetch": 50,
        "rerank_candidates": 50,
        "use_rerank": True,
    },
    ModelInfoResponse: {
        "role": "dense",
        "provider": "stub",
        "model_name": "stub",
        "device": "cpu",
        "dtype": "float32",
        "loaded": False,
    },
    VectorStoreStatus: {"collection": "rag_test", "connected": True, "points": 0},
    ModelsResponse: {
        "embedding": _model_info(),
        "sparse": _model_info(),
        "vector_store": _store_status(),
        "index": _store_status(),
    },
    DeleteResponse: {"deleted": 0},
}


class TestSchemas:
    """Границы A.8 и запрет лишних полей (mass-assignment)."""

    @pytest.mark.parametrize(
        "model", list(MINIMAL_MODELS), ids=lambda model: model.__name__
    )
    def test_extra_field_is_rejected(self, model):
        with pytest.raises(ValidationError):
            model(**MINIMAL_MODELS[model], unexpected="x")

    def test_index_request_defaults(self):
        request = IndexRequest()
        assert request.document_version == 1
        assert request.session_id == settings.DEFAULT_SESSION_ID

    @pytest.mark.parametrize(
        "payload",
        [
            {"document_version": 0},
            {"document_version": -1},
            {"session_id": ""},
            {"session_id": "x" * 129},
        ],
    )
    def test_index_request_bounds(self, payload):
        with pytest.raises(ValidationError):
            IndexRequest(**payload)

    def test_index_request_max_session_id(self):
        assert IndexRequest(session_id="x" * 128).session_id == "x" * 128

    def test_index_response_from_result(self):
        response = IndexResponse.from_result(_index_result())
        assert response.model_dump() == {
            "document_id": "doc-1",
            "session_id": "session-1",
            "collection": "rag_test",
            "indexed": 3,
            "deleted": 1,
            "embedded_batches": 1,
            "sparse_batches": 2,
            "duration_ms": 12.5,
        }

    def test_search_request_defaults(self):
        request = SearchRequest(query="запрос")
        assert request.top_k == 10
        assert request.prefetch == 50
        assert request.rerank is True
        assert request.document_id is None
        assert request.session_id == settings.DEFAULT_SESSION_ID

    @pytest.mark.parametrize(
        "payload",
        [
            {"query": ""},
            {"query": "x" * (INDEX_QUERY_MAX_CHARS + 1)},
            {"query": "q", "top_k": 0},
            {"query": "q", "top_k": 101},
            {"query": "q", "prefetch": 0},
            {"query": "q", "prefetch": 201},
            {"query": "q", "session_id": ""},
            {"query": "q", "session_id": "x" * 129},
        ],
    )
    def test_search_request_bounds(self, payload):
        with pytest.raises(ValidationError):
            SearchRequest(**payload)

    def test_search_request_accepts_boundaries(self):
        request = SearchRequest(
            query="x" * INDEX_QUERY_MAX_CHARS,
            top_k=100,
            prefetch=200,
            rerank=False,
        )
        assert len(request.query) == 2000
        assert (request.top_k, request.prefetch) == (100, 200)
        assert request.rerank is False

    def test_index_query_max_chars_is_2000(self):
        assert INDEX_QUERY_MAX_CHARS == 2000

    def test_search_hit_from_hit_maps_fields_and_truncates(self, monkeypatch):
        monkeypatch.setattr(settings, "TREE_TEXT_PREVIEW_LEN", 4)
        hit = _hit()
        response = SearchHitResponse.from_hit(hit)
        assert response.chunk_id == "chunk-1"
        assert response.score == 0.5
        assert (response.dense_score, response.sparse_score) == (0.1, 0.2)
        assert (response.rrf_score, response.rerank_score) == (0.3, 0.5)
        assert response.document_id == "doc-1"
        assert response.block_type == "table"
        assert response.breadcrumb == "Раздел > Пункт"
        assert response.text == "0123"
        assert "payload" not in response.model_dump()

    def test_search_hit_from_hit_explicit_max_chars(self):
        response = SearchHitResponse.from_hit(_hit(), max_chars=3)
        assert response.text == "012"

    def test_search_hit_from_hit_zero_limit(self):
        assert SearchHitResponse.from_hit(_hit(), max_chars=0).text == ""
        assert SearchHitResponse.from_hit(_hit(), max_chars=-5).text == ""

    def test_search_hit_from_hit_non_string_payload_values(self):
        payload = {
            "text": 123,
            "document_id": 5,
            "block_type": None,
            "breadcrumb": ["Раздел"],
        }
        response = SearchHitResponse.from_hit(_hit(payload=payload), max_chars=10)
        assert response.text == ""
        assert response.document_id is None
        assert response.block_type is None
        assert response.breadcrumb is None

    def test_search_hit_from_hit_missing_text(self):
        response = SearchHitResponse.from_hit(_hit(payload={}), max_chars=10)
        assert response.text == ""

    def test_search_response_accepts_hits_and_timings(self):
        response = SearchResponse(
            query="запрос",
            hits=[SearchHitResponse.from_hit(_hit(), max_chars=5)],
            timings=_timings(),
            top_k=10,
            prefetch=50,
            rerank_candidates=50,
            use_rerank=True,
        )
        assert response.hits[0].text == "01234"
        assert response.timings.total_ms == 10.0

    def test_search_response_from_result(self):
        response = SearchResponse.from_result(_search_result(), max_chars=4)
        assert response.query == "запрос"
        assert response.hits[0].text == "0123"
        assert response.timings.model_dump() == {
            "embedding_ms": 1.0,
            "sparse_ms": 2.0,
            "search_ms": 3.0,
            "rerank_ms": 4.0,
            "total_ms": 10.0,
        }
        assert (
            response.top_k,
            response.prefetch,
            response.rerank_candidates,
        ) == (10, 50, 50)
        assert response.use_rerank is True

    def test_search_response_from_result_uses_preview_default(self, monkeypatch):
        monkeypatch.setattr(settings, "TREE_TEXT_PREVIEW_LEN", 3)
        assert SearchResponse.from_result(_search_result()).hits[0].text == "012"

    def test_search_timings_from_dataclass(self):
        timings = SearchTimingsResponse.from_timings(_search_result().timings)
        assert timings.embedding_ms == 1.0
        assert timings.sparse_ms == 2.0
        assert timings.search_ms == 3.0
        assert timings.rerank_ms == 4.0
        assert timings.total_ms == 10.0

    def test_models_response_rerank_optional(self):
        response = ModelsResponse(
            embedding=_model_info(),
            sparse=_model_info(),
            vector_store=_store_status(),
            index=_store_status(connected=False),
        )
        assert response.rerank is None
        assert response.index.connected is False

    def test_vector_store_status_carries_error(self):
        status = VectorStoreStatus(
            collection="rag_test",
            connected=False,
            points=0,
            error="RuntimeError",
        )
        assert status.error == "RuntimeError"
        assert status.dimension is None
        assert status.sparse is None
        assert status.distance is None

    def test_delete_response(self):
        assert DeleteResponse(deleted=3).deleted == 3

    def test_error_response_requires_error_code(self):
        response = ErrorResponse(detail="safe message", error="invalid_query")
        assert response.model_dump() == {
            "detail": "safe message",
            "error": "invalid_query",
        }
        with pytest.raises(ValidationError):
            ErrorResponse(detail="safe message")


# --------------------------------------------------------------------------- #
# I4-T6: отказ info() не ломает сборку графа (телеметрия — не критичный путь)
# --------------------------------------------------------------------------- #
class _BrokenInfoEmbedding(StubEmbeddingProvider):
    """Провайдер, у которого ``info()`` падает с секретом в тексте."""

    def info(self):  # noqa: D102 - stub
        raise RuntimeError("http://user:pass@qdrant-host:6333 api_key=secret")


def test_broken_provider_info_keeps_graph_and_hides_exception(monkeypatch):
    import structlog

    broken = _BrokenInfoEmbedding(settings)
    monkeypatch.setattr(composition, "build_embedding_provider", lambda: broken)
    monkeypatch.setattr(
        composition, "build_sparse_encoder", lambda _settings: StubSparseEncoder(settings)
    )
    monkeypatch.setattr(composition, "build_reranker", lambda: StubReranker(settings))
    monkeypatch.setattr(
        composition, "build_vector_store", lambda _settings: InMemoryVectorStore(settings)
    )

    with structlog.testing.capture_logs() as logs:
        services = composition.get_services()

    assert services.embedding is broken
    events = [entry for entry in logs if entry.get("event") == "model_loaded"]
    assert events, "model_loaded должен эмититься даже при отказе info()"
    assert events[0]["role"] == "dense"
    assert events[0]["loaded"] is False
    assert events[0]["provider"] == "_BrokenInfoEmbedding"
    assert "user:pass" not in repr(logs)
