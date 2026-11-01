"""Негативные и граничные сценарии итерации 4 (I4-T6, REQ-13/16/17/19/25).

Модуль добавляет проверки, которых не было в тестах coder-задач I4-T1…T5b:

1. ``POST /api/index/{id}`` без чанков не меняет индекс (нет delete/upsert);
2. поиск с ``document_id`` чужой сессии не отдаёт хитов (скоуп R-5);
3. ``DELETE /api/index`` в сессии A не удаляет точки сессии B;
4. ``GET /api/models`` при мёртвом store — ``connected=false`` без URL/секретов;
5. ``ModelUnavailableError`` с секретом в тексте — 503 с ``model_name``, без секрета;
6. инъекции в ``session_id``/``document_id`` не дают 5xx;
7. текст поискового запроса и чанков не попадает в структурные логи;
8. ``ensure_collection`` вызывается только из composition root (F-2);
9. ``/api/models`` не считает эмбеддинги и не вызывает реранкер (REQ-25).

Все проверки offline: stub-провайдеры, ``InMemoryVectorStore``, ASGI-транспорт.
Найденные дефекты зафиксированы ``xfail(strict=True)`` с номером ``D-XX``:
зелёный набор остаётся зелёным, а после исправления тест станет ``XPASS``
и напомнит убрать маркер.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

import httpx
import pytest
import structlog

from rag_parser.api.composition import PipelineServices, get_services
from rag_parser.api.dependencies import document_store
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.main import app

pytestmark = pytest.mark.asyncio

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Текст чанка: гарантированно длиннее ``TREE_TEXT_PREVIEW_LEN``.
CHUNK_TEXT = "Длинный текст документа про машинное обучение и гибридный поиск"

#: Секрет в тексте доменной ошибки — не должен попасть ни в ответ, ни в лог.
LEAKY_SECRET = "secret token abc"

#: Учётные данные в тексте исключения хранилища.
LEAKY_URL = "http://user:pass@qdrant-host:6333"


# --------------------------------------------------------------------------- #
# Stub-окружение
# --------------------------------------------------------------------------- #
class _UnavailableStatsStore(InMemoryVectorStore):
    """Store, у которого ``stats`` падает с URL и кредами в тексте (кейс 4)."""

    def stats(self, filters: RetrievalFilters):
        raise RuntimeError(f"connection refused {LEAKY_URL}")


class _GenericFailStore(InMemoryVectorStore):
    """Store с непредвиденными (не доменными) ошибками (D-01)."""

    def search_hybrid(self, *args, **kwargs):
        raise RuntimeError(f"{LEAKY_URL} api_key={LEAKY_SECRET}")

    def delete(self, filters: RetrievalFilters):
        raise ValueError(f"boom {LEAKY_URL}")


class _FailingEmbedding(StubEmbeddingProvider):
    """Провайдер, падающий при батчевой индексации (кейс 5)."""

    def embed_batch(self, texts):
        raise ModelUnavailableError(
            LEAKY_SECRET,
            role="dense",
            model_name="qwen3",
        )


class _NoComputeEmbedding(StubEmbeddingProvider):
    """Провайдер, запрещающий любые вычисления (кейс 9, REQ-25)."""

    def embed(self, text):  # pragma: no cover - вызов = провал теста
        raise AssertionError("/api/models must not compute dense vectors")

    def embed_batch(self, texts):  # pragma: no cover
        raise AssertionError("/api/models must not compute dense vectors")

    def embed_query(self, text):  # pragma: no cover
        raise AssertionError("/api/models must not compute dense vectors")


class _NoComputeSparse(StubSparseEncoder):
    """Sparse-энкодер, запрещающий кодирование (кейс 9, REQ-25)."""

    def encode(self, text):  # pragma: no cover
        raise AssertionError("/api/models must not encode sparse vectors")

    def encode_batch(self, texts):  # pragma: no cover
        raise AssertionError("/api/models must not encode sparse vectors")

    def encode_query(self, text):  # pragma: no cover
        raise AssertionError("/api/models must not encode sparse vectors")


class _NoComputeReranker(StubReranker):
    """Реранкер, запрещающий вызов (кейс 9, REQ-25)."""

    def rerank(self, query, passages):  # pragma: no cover
        raise AssertionError("/api/models must not rerank")


def _build_services(
    *,
    store: Optional[InMemoryVectorStore] = None,
    embedding: Optional[StubEmbeddingProvider] = None,
    sparse: Optional[StubSparseEncoder] = None,
    reranker: Optional[StubReranker] = None,
) -> PipelineServices:
    actual_store = store if store is not None else InMemoryVectorStore(settings)
    actual_store.ensure_collection()
    actual_embedding = (
        embedding if embedding is not None else StubEmbeddingProvider(settings)
    )
    actual_sparse = sparse if sparse is not None else StubSparseEncoder(settings)
    actual_reranker = reranker if reranker is not None else StubReranker(settings)
    return PipelineServices(
        settings=settings,
        embedding=actual_embedding,
        sparse=actual_sparse,
        reranker=actual_reranker,
        store=actual_store,
        indexer=IndexDocumentService(
            actual_embedding, actual_sparse, actual_store, settings
        ),
        searcher=SearchService(
            actual_embedding, actual_sparse, actual_reranker, actual_store, settings
        ),
    )


@pytest.fixture(autouse=True)
def _isolated_state():
    """Чистые ``document_store`` и ``dependency_overrides`` до/после теста."""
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
    app.dependency_overrides[get_services] = lambda: services
    return services


def _install(custom: PipelineServices) -> PipelineServices:
    app.dependency_overrides[get_services] = lambda: custom
    return custom


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def _scope(
    session_id: str = settings.DEFAULT_SESSION_ID,
    *,
    document_id: Optional[str] = None,
) -> RetrievalFilters:
    return RetrievalFilters.scoped(
        session_id,
        settings.DEFAULT_TENANT_ID,
        settings.DEFAULT_SPACE_ID,
        document_id=document_id,
    )


def _chunk(index: int, text: str = CHUNK_TEXT) -> Dict[str, object]:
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


def _add_document(document_id: str, chunks: List[Dict[str, object]]) -> None:
    document_store.add(
        {
            "document_id": document_id,
            "filename": "doc.txt",
            "format": "txt",
            "markdown": "\n\n".join(str(chunk["text"]) for chunk in chunks),
            "metadata": {},
            "chunks": chunks,
            "tree": None,
        }
    )


def _assert_error(response: httpx.Response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"detail", "error"}
    assert body["error"] == code
    assert "Traceback" not in response.text
    return body


# --------------------------------------------------------------------------- #
# 1. Нет чанков -> 400, индекс не изменён
# --------------------------------------------------------------------------- #
async def test_index_without_chunks_leaves_existing_points_intact(api):
    indexed_id = str(uuid4())
    _add_document(indexed_id, [_chunk(0), _chunk(1)])
    empty_id = str(uuid4())
    _add_document(empty_id, [_chunk(1)])

    async with _client() as client:
        first = await client.post(
            f"/api/index/{indexed_id}", json={"session_id": "session-1"}
        )
        assert first.status_code == 200, first.text
        second = await client.post(
            f"/api/index/{empty_id}", json={"session_id": "session-1"}
        )
        assert second.status_code == 200, second.text
        points_before = api.store.stats(_scope("session-1")).points

        # Документ переразобран без чанков: POST должен упасть ДО delete/upsert.
        _add_document(empty_id, [])
        response = await client.post(
            f"/api/index/{empty_id}", json={"session_id": "session-1"}
        )

    body = _assert_error(response, 400, "no_chunks")
    assert "chunk" in body["detail"].lower()
    assert api.store.stats(_scope("session-1")).points == points_before
    assert api.store.stats(_scope("session-1", document_id=empty_id)).points == 1
    assert api.store.stats(_scope("session-1", document_id=indexed_id)).points == 2


# --------------------------------------------------------------------------- #
# 2-3. Скоуп сессии: поиск и удаление (R-5)
# --------------------------------------------------------------------------- #
async def test_search_with_foreign_session_document_id_returns_no_hits(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])

    async with _client() as client:
        await client.post(
            f"/api/index/{document_id}", json={"session_id": "session-a"}
        )
        own = await client.post(
            "/api/search",
            json={
                "query": "машинное обучение",
                "session_id": "session-a",
                "document_id": document_id,
            },
        )
        foreign = await client.post(
            "/api/search",
            json={
                "query": "машинное обучение",
                "session_id": "session-b",
                "document_id": document_id,
            },
        )
        foreign_all = await client.post(
            "/api/search",
            json={"query": "машинное обучение", "session_id": "session-b"},
        )

    assert own.status_code == 200, own.text
    assert own.json()["hits"], "своя сессия должна видеть документ"
    assert foreign.status_code == 200, foreign.text
    assert foreign.json()["hits"] == []
    assert foreign_all.json()["hits"] == []


async def test_delete_all_in_session_a_keeps_session_b(api):
    doc_a = str(uuid4())
    doc_b = str(uuid4())
    _add_document(doc_a, [_chunk(0)])
    _add_document(doc_b, [_chunk(0)])

    async with _client() as client:
        await client.post(f"/api/index/{doc_a}", json={"session_id": "session-a"})
        await client.post(f"/api/index/{doc_b}", json={"session_id": "session-b"})
        response = await client.delete(
            "/api/index", params={"session_id": "session-a"}
        )

    assert response.status_code == 200
    assert response.json() == {"deleted": 1}
    assert api.store.stats(_scope("session-a")).points == 0
    assert api.store.stats(_scope("session-b")).points == 1


# --------------------------------------------------------------------------- #
# 4-5. Тела ошибок без утечек (REQ-17, I-02)
# --------------------------------------------------------------------------- #
async def test_models_dead_store_reports_status_without_url_or_credentials():
    _install(_build_services(store=_UnavailableStatsStore(settings)))

    async with _client() as client:
        response = await client.get("/api/models")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["vector_store"]["connected"] is False
    assert body["index"]["connected"] is False
    assert body["embedding"]["role"] == "dense"
    for leaked in (LEAKY_URL, "user:pass", "qdrant-host", "connection refused"):
        assert leaked not in response.text


async def test_model_unavailable_detail_names_model_but_not_secret():
    _install(_build_services(embedding=_FailingEmbedding(settings)))
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0)])

    async with _client() as client:
        response = await client.post(f"/api/index/{document_id}", json={})

    body = _assert_error(response, 503, "model_unavailable")
    assert "qwen3" in body["detail"]
    assert "dense" in body["detail"]
    assert LEAKY_SECRET not in response.text


# --------------------------------------------------------------------------- #
# 6. Инъекции в session_id / document_id: никаких 5xx
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "session_id",
    [
        "'\"; DROP TABLE documents;--",
        "%27%20OR%201%3D1",
        "юникод-сессия-🔥",
        "../../etc/passwd",
    ],
)
async def test_injection_in_session_id_is_not_server_error(api, session_id):
    async with _client() as client:
        response = await client.get("/api/models", params={"session_id": session_id})

    # Значение — обычная строка скоупа (A.6), поэтому 200 допустим; 5xx — нет.
    assert response.status_code < 500, response.text
    body = response.json()
    if response.status_code == 200:
        assert body["vector_store"]["connected"] is True
    else:
        assert set(body) == {"detail", "error"}


async def test_too_long_session_id_is_client_error(api):
    async with _client() as client:
        response = await client.get(
            "/api/models", params={"session_id": "x" * 129}
        )

    _assert_error(response, 400, "invalid_params")


@pytest.mark.xfail(
    strict=True,
    reason="D-03: пустой (whitespace) session_id -> 500 configuration_error",
)
async def test_blank_session_id_is_client_error(api):
    async with _client() as client:
        response = await client.get("/api/models", params={"session_id": "   "})

    assert response.status_code < 500, response.text


@pytest.mark.parametrize(
    "document_id",
    ["'; DROP TABLE documents;--", "%00not-a-uuid", "юникод", "not-a-uuid"],
)
async def test_injection_in_document_id_path_is_client_error(api, document_id):
    async with _client() as client:
        post = await client.post(
            f"/api/index/{document_id}", json={"session_id": "session-1"}
        )
        delete = await client.delete(
            f"/api/index/{document_id}", params={"session_id": "session-1"}
        )

    for response in (post, delete):
        _assert_error(response, 400, "invalid_document_id")


async def test_search_with_non_uuid_document_id_returns_no_hits(api):
    """Не-UUID ``document_id`` в теле — не 5xx, а пустая выдача.

    D-04: путь валидируется как UUID (400), тело — нет; фильтр просто не
    совпадает ни с одной точкой. Тест фиксирует отсутствие 5xx.
    """
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0)])

    async with _client() as client:
        await client.post(f"/api/index/{document_id}", json={})
        response = await client.post(
            "/api/search",
            json={"query": "машинное обучение", "document_id": "'; DROP TABLE--"},
        )

    assert response.status_code == 200, response.text
    assert response.json()["hits"] == []


# --------------------------------------------------------------------------- #
# 7. Логи не содержат текст запроса и чанков (REQ-19)
# --------------------------------------------------------------------------- #
async def test_search_logs_do_not_contain_query_or_chunk_text(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0, "конфиденциальный текст документа")])

    async with _client() as client:
        await client.post(f"/api/index/{document_id}", json={})
        with structlog.testing.capture_logs() as logs:
            response = await client.post(
                "/api/search", json={"query": "конфиденциальный текст"}
            )

    assert response.status_code == 200, response.text
    rendered = repr(logs)
    assert "конфиденциальный текст" not in rendered
    for entry in logs:
        assert "query" not in entry
        assert "text" not in entry
        assert "markdown" not in entry


# --------------------------------------------------------------------------- #
# 8. F-2: ensure_collection — только composition root
# --------------------------------------------------------------------------- #
async def test_ensure_collection_is_called_only_from_composition():
    offenders = []
    candidates = list((REPO_ROOT / "rag_parser" / "application").rglob("*.py"))
    candidates.append(REPO_ROOT / "rag_parser" / "api" / "routes.py")
    for path in candidates:
        if "ensure_collection(" in path.read_text(encoding="utf-8"):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], offenders


# --------------------------------------------------------------------------- #
# 9. /api/models не загружает веса (REQ-25)
# --------------------------------------------------------------------------- #
async def test_models_does_not_compute_or_load_heavy_paths():
    services = _build_services(
        embedding=_NoComputeEmbedding(settings),
        sparse=_NoComputeSparse(settings),
        reranker=_NoComputeReranker(settings),
    )
    _install(services)

    async with _client() as client:
        response = await client.get("/api/models")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["embedding"]["role"] == "dense"
    assert body["sparse"]["role"] == "sparse"
    assert body["rerank"]["role"] == "rerank"


# --------------------------------------------------------------------------- #
# D-01: непредвиденная ошибка не должна отдавать str(exc) наружу
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(
    strict=True,
    reason="D-01: unhandled_exception_handler в main.py отдаёт str(exc) в 500",
)
async def test_unhandled_store_failure_does_not_leak_exception_text():
    _install(_build_services(store=_GenericFailStore(settings)))

    with structlog.testing.capture_logs() as logs:
        async with _client() as client:
            search = await client.post("/api/search", json={"query": "x"})
            delete = await client.delete(
                "/api/index", params={"session_id": "session-1"}
            )

    for response in (search, delete):
        assert response.status_code == 500, response.text
        assert LEAKY_URL not in response.text
        assert LEAKY_SECRET not in response.text
    rendered = repr(logs)
    assert LEAKY_URL not in rendered
    assert LEAKY_SECRET not in rendered
