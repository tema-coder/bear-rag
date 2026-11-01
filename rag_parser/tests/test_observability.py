"""Тесты структурных логов векторного контура (REQ-19, AC-9, I4-T3).

Проверки offline: ``structlog.testing.capture_logs`` перехватывает события
без вывода в stdout, HTTP-часть работает на ``httpx.AsyncClient`` +
``ASGITransport`` со stub-провайдерами и :class:`InMemoryVectorStore`.

Кейсы постановки:

1. ``log_event`` пишет имя события и разрешённые поля;
2. денилист: query/текст документа/секреты не попадают в вывод;
3. неизвестное событие → ``ValueError``;
4. интеграция с роутами: ``index_started``/``index_finished`` с
   ``duration_ms``, ``search_failed`` с ``error="invalid_query"``,
   ``qdrant_unavailable`` в ``GET /api/models`` при упавшем store;
5. лог индексации не содержит ни ``filename``, ни текста чанков.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from uuid import uuid4

import httpx
import pytest
import structlog

from rag_parser.api.composition import PipelineServices, get_services
from rag_parser.api.dependencies import document_store
from rag_parser.api.observability import (
    ALLOWED_FIELDS,
    DENYLIST,
    EVENTS,
    MAX_STRING_LENGTH,
    REDACTED,
    STARTED_KEY,
    WARNING_EVENTS,
    elapsed_ms,
    has_context,
    log_event,
    remember,
    request_fields,
    sanitize_fields,
)
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.main import app

#: Текст чанка, который не должен появиться ни в одном событии.
LEAKY_TEXT = "СекретныйТекстДокумента про машинное обучение и поиск"

#: Имя файла, которое не должно появиться ни в одном событии.
LEAKY_FILENAME = "secret-document.txt"

#: Секреты из денилиста (значения, а не ключи).
LEAKY_SECRETS = (
    "hf_do-not-log-this-token",
    "qdrant-api-key-do-not-log",
    "Bearer do-not-log-this",
)


class _FakeRequest:
    """Минимальный носитель ``request.state`` для unit-тестов."""

    def __init__(self) -> None:
        self.state = SimpleNamespace()


# --------------------------------------------------------------------------- #
# 1. log_event: имя события и поля
# --------------------------------------------------------------------------- #


def test_log_event_emits_event_and_allowed_fields():
    with structlog.testing.capture_logs() as logs:
        log_event("index_finished", document_id="d", indexed=3, duration_ms=12.0)

    assert len(logs) == 1
    entry = logs[0]
    assert entry["event"] == "index_finished"
    assert entry["document_id"] == "d"
    assert entry["indexed"] == 3
    assert entry["duration_ms"] == 12.0
    # Успешное событие — info (REQ-19).
    assert entry["log_level"] == "info"


def test_error_events_are_warnings():
    with structlog.testing.capture_logs() as logs:
        log_event("search_failed", session_id="s", error="invalid_query")

    assert logs[0]["event"] == "search_failed"
    assert logs[0]["log_level"] == "warning"
    assert "search_failed" in WARNING_EVENTS


# --------------------------------------------------------------------------- #
# 2. Денилист
# --------------------------------------------------------------------------- #


def test_denylist_keeps_secrets_and_query_out_of_output():
    with structlog.testing.capture_logs() as logs:
        log_event(
            "search_started",
            session_id="s-1",
            query="секретный запрос",
            text="текст документа",
            text_for_embedding="текст для эмбеддинга",
            markdown="# markdown документа",
            content="контент документа",
            filename=LEAKY_FILENAME,
            hf_token=LEAKY_SECRETS[0],
            qdrant_api_key=LEAKY_SECRETS[1],
            authorization=LEAKY_SECRETS[2],
        )

    rendered = repr(logs)
    for forbidden in (
        "секретный запрос",
        "текст документа",
        "текст для эмбеддинга",
        "# markdown документа",
        "контент документа",
        LEAKY_FILENAME,
        *LEAKY_SECRETS,
    ):
        assert forbidden not in rendered

    entry = logs[0]
    assert entry["session_id"] == "s-1"
    for denied in ("query", "text", "text_for_embedding", "markdown", "content",
                   "filename", "hf_token", "qdrant_api_key", "authorization"):
        assert denied not in entry


def test_sanitize_fields_is_pure_and_redacts_nested_values():
    payload: Dict[Any, Any] = {
        "document_id": "d",
        "query": "секретный запрос",
        "filename": LEAKY_FILENAME,
        "_started": 1.0,
        "not_allowed": "x",
        1: "нестроковый ключ",
        "error": {"text": "текст документа", "code": "invalid_query"},
        "hits": [1, {"markdown": "текст документа"}],
        "model_name": "m" * (MAX_STRING_LENGTH + 10),
        "role": object(),
        "loaded": None,
        "use_rerank": True,
    }
    snapshot = dict(payload)

    clean = sanitize_fields(payload)

    # Immutability: входной словарь не изменился.
    assert payload == snapshot
    # Денилист и внутренние/неразрешённые ключи отброшены.
    for dropped in ("query", "filename", "_started", "not_allowed", 1):
        assert dropped not in clean
    # Вложенные значения денилиста заменены на [redacted].
    assert clean["error"] == {"text": REDACTED, "code": "invalid_query"}
    assert clean["hits"] == [1, {"markdown": REDACTED}]
    # Строки усечены, объекты домена заменены именем типа, примитивы как есть.
    assert len(clean["model_name"]) == MAX_STRING_LENGTH + len("...")
    assert clean["role"] == "<object>"
    assert clean["loaded"] is None
    assert clean["use_rerank"] is True
    # Поля события — только из белого списка.
    assert set(clean) <= ALLOWED_FIELDS


def test_events_and_denylist_are_disjoint_from_allowed_fields():
    assert EVENTS == frozenset(
        {
            "index_started",
            "index_finished",
            "index_failed",
            "search_started",
            "search_finished",
            "search_failed",
            "model_loaded",
            "qdrant_unavailable",
        }
    )
    # Ни одно поле денилиста не разрешено к записи.
    assert DENYLIST.isdisjoint(ALLOWED_FIELDS)


# --------------------------------------------------------------------------- #
# 3. Неизвестное событие → ValueError
# --------------------------------------------------------------------------- #


def test_unknown_event_raises_value_error():
    with pytest.raises(ValueError):
        log_event("index_startd", document_id="d")
    with pytest.raises(ValueError):
        log_event("")


def test_request_context_helpers_without_mark():
    """Запрос без ``remember``: контекста нет, длительность неизвестна."""
    request = _FakeRequest()

    assert has_context(request) is False
    assert elapsed_ms(request) is None
    assert request_fields(request, error="x") == {"error": "x"}

    remember(request, document_id="d", **{STARTED_KEY: time.perf_counter()})

    assert has_context(request) is True
    fields = request_fields(request)
    assert fields["document_id"] == "d"
    assert fields[STARTED_KEY] > 0
    assert elapsed_ms(request) is not None


# --------------------------------------------------------------------------- #
# Stub-окружение для HTTP-тестов
# --------------------------------------------------------------------------- #


class _UnavailableStatsStore(InMemoryVectorStore):
    """Хранилище, падающее на ``stats`` (probe ``/api/models``)."""

    def stats(self, filters):  # noqa: D102 - stub
        raise RuntimeError(
            "http://qdrant-secret:6333 key=" + LEAKY_SECRETS[1]
        )


def _build_services(
    *, store: Optional[InMemoryVectorStore] = None
) -> PipelineServices:
    actual_store = store if store is not None else InMemoryVectorStore(settings)
    actual_store.ensure_collection()
    embedding = StubEmbeddingProvider(settings)
    sparse = StubSparseEncoder(settings)
    reranker = StubReranker(settings)
    return PipelineServices(
        settings=settings,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        store=actual_store,
        indexer=IndexDocumentService(embedding, sparse, actual_store, settings),
        searcher=SearchService(
            embedding, sparse, reranker, actual_store, settings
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


def _chunk(index: int) -> Dict[str, object]:
    return {
        "index": index,
        "text": LEAKY_TEXT,
        "tokens": len(LEAKY_TEXT.split()),
        "source": LEAKY_FILENAME,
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
            "filename": LEAKY_FILENAME,
            "format": "txt",
            "markdown": "\n\n".join(str(chunk["text"]) for chunk in chunks),
            "metadata": {},
            "chunks": chunks,
            "tree": None,
        }
    )


def _events(logs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {entry["event"]: entry for entry in logs if "event" in entry}


# --------------------------------------------------------------------------- #
# 4. Интеграция с роутами
# --------------------------------------------------------------------------- #


def test_model_loaded_once_per_provider(monkeypatch):
    """``model_loaded`` — ровно один раз на провайдера за сборку графа."""
    from rag_parser.api import composition

    store = InMemoryVectorStore(settings)
    monkeypatch.setattr(
        composition, "build_embedding_provider", lambda: StubEmbeddingProvider(settings)
    )
    monkeypatch.setattr(
        composition, "build_sparse_encoder", lambda _settings: StubSparseEncoder(settings)
    )
    monkeypatch.setattr(
        composition, "build_reranker", lambda: StubReranker(settings)
    )
    monkeypatch.setattr(
        composition, "build_vector_store", lambda _settings: store
    )
    composition.reset_services()
    try:
        with structlog.testing.capture_logs() as logs:
            composition.get_services()
            composition.get_services()  # синглтон: повторной сборки нет
    finally:
        composition.reset_services()

    loaded = [entry for entry in logs if entry.get("event") == "model_loaded"]
    assert [entry["role"] for entry in loaded] == ["dense", "sparse", "rerank"]
    assert all(entry["loaded"] is True for entry in loaded)
    assert all(entry["provider"] for entry in loaded)


@pytest.mark.asyncio
async def test_index_and_invalid_search_emit_events(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])

    with structlog.testing.capture_logs() as logs:
        async with _client() as client:
            indexed = await client.post(f"/api/index/{document_id}", json={})
            failed = await client.post("/api/search", json={"query": ""})

    assert indexed.status_code == 200, indexed.text
    assert failed.status_code == 400, failed.text

    events = _events(logs)
    assert "index_started" in events
    assert "index_finished" in events
    assert events["index_started"]["document_id"] == document_id
    assert events["index_started"]["chunks"] == 2
    finished = events["index_finished"]
    assert finished["indexed"] == 2
    assert finished["embedded_batches"] >= 1
    assert isinstance(finished["duration_ms"], float)
    assert finished["duration_ms"] >= 0

    assert "search_failed" in events
    assert events["search_failed"]["error"] == "invalid_query"
    assert events["search_failed"]["duration_ms"] is not None
    assert "search_finished" not in events


@pytest.mark.asyncio
async def test_successful_search_emits_started_and_finished(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])
    async with _client() as client:
        indexed = await client.post(f"/api/index/{document_id}", json={})
        assert indexed.status_code == 200, indexed.text
        with structlog.testing.capture_logs() as logs:
            response = await client.post(
                "/api/search", json={"query": "машинное обучение", "top_k": 5}
            )

    assert response.status_code == 200, response.text
    body = response.json()
    events = _events(logs)
    assert events["search_started"]["top_k"] == 5
    assert events["search_started"]["prefetch"] == 50
    assert events["search_started"]["use_rerank"] is True
    finished = events["search_finished"]
    assert finished["hits"] == len(body["hits"])
    for field in ("embedding_ms", "sparse_ms", "search_ms", "rerank_ms", "total_ms"):
        assert isinstance(finished[field], float)
    # Текст запроса/хитов в события не попадает.
    assert "машинное обучение" not in repr(logs)


@pytest.mark.asyncio
async def test_models_probe_emits_qdrant_unavailable():
    _install(_build_services(store=_UnavailableStatsStore(settings)))

    with structlog.testing.capture_logs() as logs:
        async with _client() as client:
            response = await client.get("/api/models")

    assert response.status_code == 200, response.text
    entry = _events(logs)["qdrant_unavailable"]
    assert entry["error_class"] == "RuntimeError"
    assert entry["collection"] == settings.QDRANT_COLLECTION
    assert LEAKY_SECRETS[1] not in repr(logs)


@pytest.mark.asyncio
async def test_no_chunks_and_not_found_emit_index_failed(api):
    missing = str(uuid4())
    empty_id = str(uuid4())
    _add_document(empty_id, [])

    with structlog.testing.capture_logs() as logs:
        async with _client() as client:
            not_found = await client.post(f"/api/index/{missing}", json={})
            no_chunks = await client.post(f"/api/index/{empty_id}", json={})

    assert not_found.status_code == 404
    assert no_chunks.status_code == 400

    failed = [e for e in logs if e.get("event") == "index_failed"]
    assert len(failed) == 1
    assert failed[0]["error"] == "no_chunks"
    assert failed[0]["document_id"] == empty_id


# --------------------------------------------------------------------------- #
# 5. Лог индексации не содержит filename и текста чанков
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_index_events_do_not_leak_filename_or_chunk_text(api):
    document_id = str(uuid4())
    _add_document(document_id, [_chunk(0), _chunk(1)])

    with structlog.testing.capture_logs() as logs:
        async with _client() as client:
            response = await client.post(f"/api/index/{document_id}", json={})

    assert response.status_code == 200, response.text
    rendered = repr(logs)
    assert LEAKY_FILENAME not in rendered
    assert LEAKY_TEXT not in rendered
    for entry in logs:
        assert "filename" not in entry
        assert "text" not in entry
        assert "text_for_embedding" not in entry
        assert "markdown" not in entry
        assert "query" not in entry
