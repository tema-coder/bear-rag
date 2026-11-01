"""HTTP-тесты векторного контура: index/search/models/delete (A.8, I4-T2).

Все проверки offline: ``httpx.AsyncClient`` + ``ASGITransport``,
``app.dependency_overrides[get_services]`` на ``PipelineServices`` из
stub-провайдеров и :class:`InMemoryVectorStore`. Сеть, веса и Qdrant не
используются.

Покрываемые кейсы постановки:

1. индексация + идемпотентность AC-2;
2. 404 ``not_found`` / 400 ``no_chunks``;
3. поиск, усечение текста, ``invalid_query`` и лишнее поле;
4. 503 ``qdrant_unavailable`` без текста исключения;
5. 503 ``model_unavailable`` без ``str(exc)``;
6. ``/api/models`` без загрузки весов и ``connected=false`` при отказе store;
7. удаление и изоляция сессий (R-5);
8. невалидный UUID в пути.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional
from uuid import uuid4

import httpx
import pytest
from starlette.datastructures import Headers

import rag_parser.main as main_module
from rag_parser.api.composition import PipelineServices, get_services
from rag_parser.api.dependencies import document_store
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.core.errors import (
    ConfigurationError,
    ModelUnavailableError,
    VectorStoreUnavailableError,
)
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.main import app

pytestmark = pytest.mark.asyncio

#: Длинный текст: гарантированно больше ``TREE_TEXT_PREVIEW_LEN`` (30).
LONG_TEXT = "Очень длинный текст документа про машинное обучение и поиск"


# --------------------------------------------------------------------------- #
# Stub-окружение
# --------------------------------------------------------------------------- #


class _FailingEmbedding(StubEmbeddingProvider):
    """Провайдер, падающий при батчевой индексации (кейс 5)."""

    def embed_batch(self, texts):
        raise ModelUnavailableError(
            "CUDA OOM: do-not-leak-in-body",
            role="dense",
            model_name="qwen3",
        )


class _UnavailableSearchStore(InMemoryVectorStore):
    """Хранилище, недоступное на поиске (кейс 4)."""

    def search_hybrid(self, *args, **kwargs):
        raise VectorStoreUnavailableError(
            "http://qdrant-secret:6333 key=do-not-leak-in-body"
        )


class _UnavailableStatsStore(InMemoryVectorStore):
    """Хранилище, падающее на ``stats`` (кейс 6)."""

    def stats(self, filters):
        raise RuntimeError("http://qdrant-secret:6333 key=do-not-leak-in-body")


class _MisconfiguredStore(InMemoryVectorStore):
    """Хранилище с ``ConfigurationError``: доменная ошибка не мапится в 503."""

    def delete(self, filters):
        raise ConfigurationError("http://qdrant-secret:6333 key=do-not-leak-in-body")


def _build_services(
    *,
    store: Optional[InMemoryVectorStore] = None,
    embedding=None,
    config=None,
) -> PipelineServices:
    config = config if config is not None else settings
    actual_store = (
        store if store is not None else InMemoryVectorStore(config)
    )
    actual_store.ensure_collection()
    actual_embedding = (
        embedding if embedding is not None else StubEmbeddingProvider(config)
    )
    sparse = StubSparseEncoder(config)
    reranker = StubReranker(config)
    return PipelineServices(
        settings=config,
        embedding=actual_embedding,
        sparse=sparse,
        reranker=reranker,
        store=actual_store,
        indexer=IndexDocumentService(
            actual_embedding, sparse, actual_store, config
        ),
        searcher=SearchService(
            actual_embedding, sparse, reranker, actual_store, config
        ),
    )


@pytest.fixture(autouse=True)
def _isolated_state():
    """Чистые document_store и dependency_overrides до/после каждого теста."""
    app.dependency_overrides.clear()
    document_store.clear()
    yield
    app.dependency_overrides.clear()
    document_store.clear()


@pytest.fixture
def services() -> PipelineServices:
    return _build_services()


@pytest.fixture
def api(services: PipelineServices) -> PipelineServices:
    """Подменяет composition root на offline-граф."""
    app.dependency_overrides[get_services] = lambda: services
    return services


def _install(custom: PipelineServices) -> PipelineServices:
    """Устанавливает произвольный граф (для отказных сценариев)."""
    app.dependency_overrides[get_services] = lambda: custom
    return custom


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def _scope(session_id: str = settings.DEFAULT_SESSION_ID) -> RetrievalFilters:
    return RetrievalFilters.scoped(
        session_id,
        settings.DEFAULT_TENANT_ID,
        settings.DEFAULT_SPACE_ID,
    )


def _chunk(index: int, text: str = LONG_TEXT) -> Dict[str, object]:
    return {
        "index": index,
        "text": text,
        "tokens": len(text.split()),
        "source": "doc.txt",
        "metadata": {"chunk_type": "text"},
        "text_for_embedding": None,
        "breadcrumb": None,
        "parent_id": None,
        "chunk_order": index,
    }


def _add_document(
    document_id: str,
    chunks: List[Dict[str, object]],
) -> Dict[str, object]:
    document = {
        "document_id": document_id,
        "filename": "doc.txt",
        "format": "txt",
        "markdown": "\n\n".join(str(chunk["text"]) for chunk in chunks),
        "metadata": {},
        "chunks": chunks,
        "tree": None,
    }
    document_store.add(document)
    return document


def _assert_error(response: httpx.Response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"detail", "error"}
    assert body["error"] == code
    assert "Traceback" not in response.text
    return body


# --------------------------------------------------------------------------- #
# 1. Индексация и идемпотентность (AC-2)
# --------------------------------------------------------------------------- #


async def test_index_returns_schema_and_reindex_is_idempotent(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])

    async with _client() as client:
        first = await client.post(f"/api/index/{document_id}", json={})
        assert first.status_code == 200, first.text
        first_body = first.json()
        assert set(first_body) == {
            "document_id",
            "session_id",
            "collection",
            "indexed",
            "deleted",
            "embedded_batches",
            "sparse_batches",
            "duration_ms",
        }
        assert first_body["document_id"] == document_id
        assert first_body["indexed"] == 2
        assert first_body["deleted"] == 0
        assert first_body["embedded_batches"] == 1
        points_after_first = api.store.stats(_scope()).points
        assert points_after_first == 2

        second = await client.post(f"/api/index/{document_id}", json={})
        assert second.status_code == 200, second.text
        second_body = second.json()
        assert second_body["indexed"] == 2
        assert second_body["deleted"] == 2
        assert api.store.stats(_scope()).points == points_after_first


async def test_index_uses_session_scope_only_from_request(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0)])

    async with _client() as client:
        response = await client.post(
            f"/api/index/{document_id}", json={"session_id": "session-1"}
        )
        assert response.status_code == 200, response.text
        assert response.json()["session_id"] == "session-1"

    assert api.store.stats(_scope("session-1")).points == 1
    assert api.store.stats(_scope("session-2")).points == 0


# --------------------------------------------------------------------------- #
# 2. 404 not_found / 400 no_chunks
# --------------------------------------------------------------------------- #


async def test_index_unknown_document_returns_not_found(api):
    missing = str(uuid4())
    async with _client() as client:
        response = await client.post(f"/api/index/{missing}", json={})
    body = _assert_error(response, 404, "not_found")
    assert missing in body["detail"]


async def test_index_document_without_chunks_returns_no_chunks(api):
    document_id = str(uuid4())
    _add_document(document_id, [])
    async with _client() as client:
        response = await client.post(f"/api/index/{document_id}", json={})
    body = _assert_error(response, 400, "no_chunks")
    assert "chunk" in body["detail"].lower()


# --------------------------------------------------------------------------- #
# 3. Поиск и валидация запроса
# --------------------------------------------------------------------------- #


async def test_search_returns_sorted_truncated_hits_with_timings(api):
    document_id = str(uuid4())
    _add_document(
        document_id,
        [
            _chunk(0, LONG_TEXT + " номер один"),
            _chunk(1, LONG_TEXT + " номер два"),
        ],
    )
    async with _client() as client:
        await client.post(f"/api/index/{document_id}", json={})
        response = await client.post(
            "/api/search",
            json={"query": "машинное обучение", "top_k": 10},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["hits"], "ожидались хиты в in-memory хранилище"
    scores = [hit["score"] for hit in body["hits"]]
    assert scores == sorted(scores, reverse=True)
    for hit in body["hits"]:
        assert len(hit["text"]) <= settings.TREE_TEXT_PREVIEW_LEN
    assert set(body["timings"]) == {
        "embedding_ms",
        "sparse_ms",
        "search_ms",
        "rerank_ms",
        "total_ms",
    }


@pytest.mark.parametrize("query", ["", " ", "x" * 2001])
async def test_search_invalid_query_returns_invalid_query(api, query):
    async with _client() as client:
        response = await client.post("/api/search", json={"query": query})
    _assert_error(response, 400, "invalid_query")


async def test_search_rejects_extra_field(api):
    async with _client() as client:
        response = await client.post(
            "/api/search", json={"query": "x", "unexpected": 1}
        )
    _assert_error(response, 400, "invalid_params")


# --------------------------------------------------------------------------- #
# 4-5. Отказы хранилища и модели
# --------------------------------------------------------------------------- #


async def test_search_store_unavailable_maps_to_qdrant_unavailable():
    custom = _install(_build_services(store=_UnavailableSearchStore(settings)))
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0)])
    async with _client() as client:
        # Индексация проходит: падает только поиск.
        indexed = await client.post(f"/api/index/{document_id}", json={})
        assert indexed.status_code == 200, indexed.text
        response = await client.post("/api/search", json={"query": "текст"})

    body = _assert_error(response, 503, "qdrant_unavailable")
    assert "qdrant-secret" not in body["detail"]
    assert "do-not-leak-in-body" not in response.text
    assert custom.store is not None


async def test_index_model_unavailable_maps_to_model_unavailable():
    custom = _install(_build_services(embedding=_FailingEmbedding(settings)))
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0)])
    async with _client() as client:
        response = await client.post(f"/api/index/{document_id}", json={})

    body = _assert_error(response, 503, "model_unavailable")
    assert "qwen3" in body["detail"]
    assert "dense" in body["detail"]
    assert "do-not-leak-in-body" not in response.text
    assert custom.store.stats(_scope()).points == 0


async def test_configuration_error_is_not_masked_by_store_unavailable():
    """Доменная ``ConfigurationError`` сохраняет свой маппинг (500), без утечек."""
    _install(_build_services(store=_MisconfiguredStore(settings)))
    async with _client() as client:
        response = await client.delete(
            "/api/index", params={"session_id": "session-1"}
        )

    body = _assert_error(response, 500, "configuration_error")
    assert body["detail"] == "Service configuration error"
    assert "qdrant-secret" not in response.text
    assert "do-not-leak-in-body" not in response.text


# --------------------------------------------------------------------------- #
# 6. /api/models
# --------------------------------------------------------------------------- #


async def test_models_reports_info_and_store_status(api):
    async with _client() as client:
        response = await client.get("/api/models")
    assert response.status_code == 200, response.text
    body = response.json()
    embedding = body["embedding"]
    assert embedding["role"] == "dense"
    assert embedding["model_name"]
    assert embedding["dimension"] == settings.EMBEDDING_DIM
    assert embedding["device"] == "cpu"
    assert embedding["dtype"] == "float32"
    assert embedding["loaded"] is True
    assert body["sparse"]["role"] == "sparse"
    assert body["rerank"]["role"] == "rerank"
    assert body["vector_store"]["connected"] is True
    assert body["vector_store"]["collection"] == settings.QDRANT_COLLECTION
    assert body["vector_store"]["points"] == 0
    assert body["index"] == body["vector_store"]


async def test_models_store_failure_is_status_not_5xx():
    _install(_build_services(store=_UnavailableStatsStore(settings)))
    async with _client() as client:
        response = await client.get("/api/models")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["vector_store"]["connected"] is False
    assert body["vector_store"]["error"] == "RuntimeError"
    assert body["index"]["connected"] is False
    assert "qdrant-secret" not in response.text
    assert "do-not-leak-in-body" not in response.text


async def test_models_blank_session_id_is_invalid_params(api):
    async with _client() as client:
        response = await client.get("/api/models", params={"session_id": " "})
    _assert_error(response, 400, "invalid_params")


# --------------------------------------------------------------------------- #
# 7. Удаление и изоляция сессий (R-5)
# --------------------------------------------------------------------------- #


async def test_delete_scoped_to_requested_session(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])
    async with _client() as client:
        indexed = await client.post(
            f"/api/index/{document_id}", json={"session_id": "session-1"}
        )
        assert indexed.status_code == 200, indexed.text

        foreign = await client.delete(
            f"/api/index/{document_id}", params={"session_id": "session-2"}
        )
        _assert_error(foreign, 404, "not_found")
        assert api.store.stats(_scope("session-1")).points == 2

        foreign_all = await client.delete(
            "/api/index", params={"session_id": "session-2"}
        )
        assert foreign_all.json() == {"deleted": 0}
        assert api.store.stats(_scope("session-1")).points == 2

        own = await client.delete(
            f"/api/index/{document_id}", params={"session_id": "session-1"}
        )
        assert own.status_code == 200
        assert own.json() == {"deleted": 2}
        assert api.store.stats(_scope("session-1")).points == 0


async def test_delete_whole_session(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])
    async with _client() as client:
        await client.post(
            f"/api/index/{document_id}", json={"session_id": "session-1"}
        )
        response = await client.delete(
            "/api/index", params={"session_id": "session-1"}
        )
    assert response.status_code == 200
    assert response.json() == {"deleted": 2}
    assert api.store.stats(_scope("session-1")).points == 0


async def test_delete_unknown_document_returns_not_found(api):
    """D-06: неизвестный в скоупе документ — 404, а не 200 ``deleted=0``."""
    missing = str(uuid4())
    async with _client() as client:
        response = await client.delete(
            f"/api/index/{missing}", params={"session_id": "session-1"}
        )
    _assert_error(response, 404, "not_found")


async def test_delete_document_twice_returns_not_found(api):
    """D-06: повторное удаление того же документа — 404 (точек уже нет)."""
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0)])
    async with _client() as client:
        await client.post(
            f"/api/index/{document_id}", json={"session_id": "session-1"}
        )
        first = await client.delete(
            f"/api/index/{document_id}", params={"session_id": "session-1"}
        )
        second = await client.delete(
            f"/api/index/{document_id}", params={"session_id": "session-1"}
        )
    assert first.status_code == 200
    assert first.json() == {"deleted": 1}
    _assert_error(second, 404, "not_found")


async def test_delete_session_is_still_idempotent(api):
    """``DELETE /api/index`` остаётся идемпотентным: 200 ``deleted=0``."""
    async with _client() as client:
        first = await client.delete("/api/index", params={"session_id": "empty"})
        second = await client.delete("/api/index", params={"session_id": "empty"})
    assert first.status_code == 200
    assert first.json() == {"deleted": 0}
    assert second.json() == {"deleted": 0}


@pytest.mark.parametrize(
    "stored_form,path_form",
    [("hex", "dashed"), ("dashed", "hex")],
)
async def test_index_and_delete_document_by_uuid_forms(
    api, stored_form, path_form
):
    """D-07: документ находится по 32-hex и по dashed-UUID в любой комбинации."""
    document_uuid = uuid4()
    stored_id = document_uuid.hex if stored_form == "hex" else str(document_uuid)
    path_id = str(document_uuid) if path_form == "dashed" else document_uuid.hex
    _add_document(stored_id, [_chunk(0), _chunk(1)])

    async with _client() as client:
        indexed = await client.post(
            f"/api/index/{path_id}", json={"session_id": "session-1"}
        )
        deleted = await client.delete(
            f"/api/index/{path_id}", params={"session_id": "session-1"}
        )

    assert indexed.status_code == 200, indexed.text
    assert indexed.json()["document_id"] == path_id
    assert indexed.json()["indexed"] == 2
    assert deleted.status_code == 200, deleted.text
    assert deleted.json() == {"deleted": 2}
    assert api.store.stats(_scope("session-1")).points == 0


# --------------------------------------------------------------------------- #
# 8. Невалидный UUID в пути
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["post", "delete"])
async def test_invalid_document_id_in_path_returns_400(api, method):
    async with _client() as client:
        if method == "post":
            response = await client.post("/api/index/not-a-uuid", json={})
        else:
            response = await client.delete("/api/index/not-a-uuid")
    _assert_error(response, 400, "invalid_document_id")


# --------------------------------------------------------------------------- #
# 9. Условия security-I4-T7b: M-02 (лимит чанков), L-02 (лимит JSON-тела)
# --------------------------------------------------------------------------- #


async def test_index_over_chunk_limit_returns_413_and_keeps_index():
    """M-02: 413 ``too_many_chunks`` без текста, индекс не меняется.

    Лимит задаётся копией настроек в ``PipelineServices`` — глобальный
    ``settings`` (singleton) не мутируется.
    """
    config = settings.model_copy(update={"MAX_CHUNKS_PER_DOCUMENT": 2})
    custom = _install(_build_services(config=config))

    existing = str(uuid4())
    _add_document(existing, [_chunk(0)])
    async with _client() as client:
        indexed = await client.post(f"/api/index/{existing}", json={})
        assert indexed.status_code == 200, indexed.text

        over = str(uuid4())
        _add_document(over, [_chunk(0), _chunk(1), _chunk(2)])
        before = custom.store.stats(_scope()).points
        response = await client.post(f"/api/index/{over}", json={})

    body = response.json()
    assert response.status_code == 413, response.text
    assert body["error"] == "too_many_chunks"
    assert body["detail"] == "Document has too many chunks"
    assert body["count"] == 3
    assert body["limit"] == 2
    assert LONG_TEXT not in response.text
    assert custom.store.stats(_scope()).points == before == 1


async def test_search_body_over_limit_returns_payload_too_large(api):
    """L-02: ``Content-Length`` > 1 MiB на ``/api/search`` → 413 без деталей."""
    limit = main_module.JSON_BODY_LIMIT_BYTES
    body = b"x" * (limit + 1)

    async with _client() as client:
        response = await client.post(
            "/api/search",
            content=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(limit + 1),
            },
        )

    assert response.status_code == 413, response.text
    assert response.json() == {
        "detail": "Request body is too large",
        "error": "payload_too_large",
    }


async def test_json_body_limit_ignores_malformed_content_length():
    """Нечисловой ``Content-Length`` не роняет middleware (ветка ``ValueError``)."""
    sentinel = object()

    async def call_next(_request):
        return sentinel

    request = SimpleNamespace(
        url=SimpleNamespace(path="/api/search"),
        headers=Headers({"content-length": "not-a-number"}),
    )

    assert (
        await main_module.limit_json_body(request, call_next) is sentinel
    )
