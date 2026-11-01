"""Регрессии условий security-аудита I4 (M-02, M-03, L-01…L-04).

Каждый тест закрепляет одно условие ``docs/security-reports/security-I4-T7.md``
(§9 п.3–8) и постановки ``specs/tasks/coder-I4-T7b-security-fixes.md``:

* **M-02** — предел чанков на документ проверяется до провайдеров и до
  ``delete``/``upsert``; API отвечает 413 ``too_many_chunks`` с ``count``/
  ``limit`` и без текста;
* **M-03** — ``validation_error`` логирует только ``loc``/``type``/``msg``,
  тело/query в лог не попадают;
* **L-01** — единая каноническая (dashed) форма ``document_id`` в API, UI,
  payload и фильтрах; удаление выбранного документа в UI действительно
  удаляет точки, созданные по hex-id;
* **L-02** — лимит JSON-тела 1 MiB только для ``/api/index*``, ``/api/search``
  и ``/api/models``; ``/api/parse`` не затрагивается;
* **L-03** — ``session_id`` в UI-логах санитизирован (без ``\\n`` и
  подделанных ``[ERROR]``-строк);
* **L-04** — ``/api/parse`` 500 отдаёт фиксированный ``Parsing failed``.

Всё offline: stub-провайдеры, ``InMemoryVectorStore``, ASGI-транспорт.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import ValidationError

import rag_parser.main as main_module
from rag_parser.api.composition import PipelineServices, get_services
from rag_parser.api.dependencies import DocumentStore, document_store
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import Settings, settings
from rag_parser.core.entities import Chunk
from rag_parser.core.errors import TooManyChunksError
from rag_parser.core.ids import canonical_document_id
from rag_parser.core.ports import RetrievalFilters
from rag_parser.frontend import index_search_tab as tab
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.main import app

#: Текст чанка, который не должен утечь в ответ/лог.
SECRET_TEXT = "СЕКРЕТНЫЙ-ТЕКСТ-ЧАНКА-do-not-leak"

#: Query из аудита M-03 — не должен попасть в лог/ответ.
SECRET_QUERY = "СЕКРЕТНЫЙ-ЗАПРОС"


# --------------------------------------------------------------------------- #
# Stub-окружение (общее для HTTP и UI-кейсов)
# --------------------------------------------------------------------------- #
class _ExplodingEmbedding(StubEmbeddingProvider):
    """Провайдер-сторож: вызываться не должен (проверка «до побочных эффектов»)."""

    def embed_batch(self, texts):
        raise AssertionError("embed_batch must not be called past the chunk limit")


def _build_services(
    *,
    store: Optional[InMemoryVectorStore] = None,
    embedding: Any = None,
    config: Any = None,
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
    app.dependency_overrides.clear()
    document_store.clear()
    yield
    app.dependency_overrides.clear()
    document_store.clear()


@pytest.fixture
def api() -> PipelineServices:
    services = _build_services()
    app.dependency_overrides[get_services] = lambda: services
    return services


def _install(custom: PipelineServices) -> PipelineServices:
    """Устанавливает произвольный граф сервисов (без мутации global settings)."""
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


def _chunk_dict(index: int, text: str = SECRET_TEXT) -> Dict[str, object]:
    return {
        "index": index,
        "text": text,
        "tokens": 1,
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


def _entity_chunk(document_id: UUID, index: int) -> Chunk:
    return Chunk(
        id=uuid4(),
        document_id=document_id,
        document_version=1,
        sequence=index,
        text=f"{SECRET_TEXT} {index}",
        token_count=1,
    )


# --------------------------------------------------------------------------- #
# M-02: предел чанков/векторов на документ
# --------------------------------------------------------------------------- #
def test_too_many_chunks_rejected_before_providers_and_store():
    """10 001 чанк при дефолтном лимите: ошибка до embed/encode/delete/upsert."""
    document_id = uuid4()
    store = InMemoryVectorStore(settings)
    store.ensure_collection()
    embedding = _ExplodingEmbedding(settings)
    service = IndexDocumentService(
        embedding, StubSparseEncoder(settings), store, settings
    )
    chunks = [_entity_chunk(document_id, index) for index in range(10_001)]

    with pytest.raises(TooManyChunksError) as excinfo:
        service.execute(
            document_id=str(document_id),
            chunks=chunks,
            session_id="session-1",
            filename="doc.txt",
            mime_type="text/plain",
            document_version=1,
        )

    assert excinfo.value.count == 10_001
    assert excinfo.value.limit == settings.MAX_CHUNKS_PER_DOCUMENT
    assert store.stats(_scope("session-1")).points == 0


@pytest.mark.asyncio
async def test_index_over_limit_returns_413_without_text():
    """3 чанка при лимите 2: 413 ``too_many_chunks``, индекс не меняется."""
    config = settings.model_copy(update={"MAX_CHUNKS_PER_DOCUMENT": 2})
    custom = _install(_build_services(config=config))
    document_id = str(uuid4())
    _add_document(document_id, [_chunk_dict(0), _chunk_dict(1), _chunk_dict(2)])

    async with _client() as client:
        response = await client.post(f"/api/index/{document_id}", json={})

    assert response.status_code == 413, response.text
    body = response.json()
    assert body["error"] == "too_many_chunks"
    assert body["count"] == 3
    assert body["limit"] == 2
    assert SECRET_TEXT not in response.text
    assert custom.store.stats(_scope()).points == 0


@pytest.mark.asyncio
async def test_index_exactly_at_limit_succeeds():
    """Ровно лимит — валидный запрос: 200, точки записаны."""
    config = settings.model_copy(update={"MAX_CHUNKS_PER_DOCUMENT": 2})
    custom = _install(_build_services(config=config))
    document_id = str(uuid4())
    _add_document(document_id, [_chunk_dict(0), _chunk_dict(1)])

    async with _client() as client:
        response = await client.post(f"/api/index/{document_id}", json={})

    assert response.status_code == 200, response.text
    assert response.json()["indexed"] == 2
    assert custom.store.stats(_scope()).points == 2


def test_max_chunks_per_document_config_bounds():
    """Конфиг: дефолт 10 000, значения вне [100, 1 000 000] отвергаются."""
    assert Settings(_env_file=None).MAX_CHUNKS_PER_DOCUMENT == 10_000
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MAX_CHUNKS_PER_DOCUMENT=99)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MAX_CHUNKS_PER_DOCUMENT=1_000_001)


# --------------------------------------------------------------------------- #
# M-03: validation_error без тела запроса
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_search_validation_error_does_not_echo_query(api):
    """Невалидный ``top_k`` — стандартный 400 без эха query и ``input``."""
    async with _client() as client:
        response = await client.post(
            "/api/search", json={"query": SECRET_QUERY, "top_k": -1}
        )

    assert response.status_code == 400, response.text
    assert response.json() == {
        "detail": "Invalid request parameters",
        "error": "invalid_params",
    }
    assert SECRET_QUERY not in response.text


@pytest.mark.asyncio
async def test_validation_error_log_contains_only_safe_fields(api, monkeypatch):
    """FastAPI-уровневая ошибка тела: в логе только ``loc``/``type``/``msg``."""
    captured: List[tuple[str, Dict[str, Any]]] = []

    class _CaptureLogger:
        def _record(self, event: str, **fields: Any) -> None:
            captured.append((event, fields))

        info = _record
        warning = _record
        error = _record

    monkeypatch.setattr(main_module, "logger", _CaptureLogger())

    async with _client() as client:
        response = await client.post("/api/search", json=[SECRET_QUERY])

    assert response.status_code == 400, response.text
    assert SECRET_QUERY not in response.text
    assert SECRET_QUERY not in repr(captured)

    validation_events = [fields for event, fields in captured if event == "validation_error"]
    assert validation_events, "ожидалось событие validation_error"
    for fields in validation_events:
        for error in fields["errors"]:
            assert set(error) == {"loc", "type", "msg"}


# --------------------------------------------------------------------------- #
# L-01: каноническая форма document_id
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw",
    [
        "6F1C8F0E9F2A4D3B8C1E5A7D0B2C4E6F",
        "6f1c8f0e9f2a4d3b8c1e5a7d0b2c4e6f",
        "6f1c8f0e-9f2a-4d3b-8c1e-5a7d0b2c4e6f",
        UUID("6f1c8f0e-9f2a-4d3b-8c1e-5a7d0b2c4e6f"),
    ],
)
def test_canonical_document_id_forms(raw):
    assert (
        canonical_document_id(raw)
        == "6f1c8f0e-9f2a-4d3b-8c1e-5a7d0b2c4e6f"
    )


def test_canonical_document_id_keeps_legacy_ids():
    assert canonical_document_id("legacy-document-1") == "legacy-document-1"


@pytest.mark.asyncio
async def test_index_and_delete_dashed_after_hex_storage(api):
    """Store под hex → index/delete по dashed работают (payload канонический)."""
    document_uuid = uuid4()
    _add_document(document_uuid.hex, [_chunk_dict(0), _chunk_dict(1)])

    async with _client() as client:
        indexed = await client.post(
            f"/api/index/{document_uuid}", json={"session_id": "session-1"}
        )
        deleted = await client.delete(
            f"/api/index/{document_uuid}", params={"session_id": "session-1"}
        )

    assert indexed.status_code == 200, indexed.text
    assert indexed.json()["indexed"] == 2
    assert deleted.status_code == 200, deleted.text
    assert deleted.json() == {"deleted": 2}
    assert api.store.stats(_scope("session-1")).points == 0


def test_ui_delete_selected_document_with_hex_id_removes_points():
    """L-01: id из ``DocumentStore`` (hex) удаляет точки, созданные по hex."""
    services = _build_services()
    documents = DocumentStore()
    document_uuid = uuid4()
    document_id = document_uuid.hex
    documents.add(
        {
            "document_id": document_id,
            "filename": "doc.txt",
            "format": "txt",
            "markdown": SECRET_TEXT,
            "metadata": {},
            "chunks": [_chunk_dict(0), _chunk_dict(1)],
            "tree": None,
        }
    )

    tab.index_document(
        services,
        document_id=document_id,
        session_id="session-1",
        document_version=1,
        document_store=documents,
    )
    assert services.store.stats(_scope("session-1")).points == 2

    result = tab.delete_index(
        services, session_id="session-1", document_id=document_id
    )

    assert result["deleted"] == 2
    assert result["points"] == 0
    assert services.store.stats(_scope("session-1")).points == 0


def test_ui_search_by_hex_document_id_matches_canonical_payload():
    """L-01: фильтр поиска по hex-id находит точки с dashed document_id."""
    services = _build_services()
    documents = DocumentStore()
    document_uuid = uuid4()
    document_id = document_uuid.hex
    documents.add(
        {
            "document_id": document_id,
            "filename": "doc.txt",
            "format": "txt",
            "markdown": SECRET_TEXT,
            "metadata": {},
            "chunks": [_chunk_dict(0)],
            "tree": None,
        }
    )
    tab.index_document(
        services,
        document_id=document_id,
        session_id="session-1",
        document_version=1,
        document_store=documents,
    )

    result = tab.run_search(
        services,
        query="документ",
        session_id="session-1",
        document_id=document_id,
        top_k=5,
        use_rerank=False,
    )

    assert result["hits"], "канонизация document_id должна найти хит"


# --------------------------------------------------------------------------- #
# L-02: лимит JSON-тела
# --------------------------------------------------------------------------- #
def test_json_body_limit_applies_only_to_vector_paths():
    assert main_module._is_json_body_limited("/api/search")
    assert main_module._is_json_body_limited("/api/models")
    assert main_module._is_json_body_limited("/api/index")
    assert main_module._is_json_body_limited("/api/index/abc")
    assert not main_module._is_json_body_limited("/api/parse")
    assert not main_module._is_json_body_limited("/api/parse/abc/download")
    assert not main_module._is_json_body_limited("/api/health")


@pytest.mark.asyncio
async def test_search_body_over_one_mib_returns_413(api):
    """2 MiB в ``/api/search`` — 413 ``payload_too_large`` без деталей."""
    body = b"x" * (2 * 1024 * 1024)
    async with _client() as client:
        response = await client.post(
            "/api/search",
            content=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )

    assert response.status_code == 413, response.text
    assert response.json() == {
        "detail": "Request body is too large",
        "error": "payload_too_large",
    }


@pytest.mark.asyncio
async def test_parse_is_not_limited_by_json_body_limit():
    """``/api/parse`` не перехватывается лимитом JSON-тела (multipart/лимит файла)."""
    body = b"x" * (2 * 1024 * 1024)
    async with _client() as client:
        response = await client.post(
            "/api/parse",
            content=body,
            headers={"Content-Type": "application/octet-stream"},
        )

    assert response.status_code != 413 or response.json().get("error") != (
        "payload_too_large"
    )


# --------------------------------------------------------------------------- #
# L-03: санитизация session_id в логах UI
# --------------------------------------------------------------------------- #
def test_safe_session_id_removes_newlines_and_forgery():
    sanitized = tab.safe_session_id("x\n[ERROR] forged")

    assert "\n" not in sanitized
    assert "\r" not in sanitized
    assert "[ERROR] forged" not in sanitized
    assert len(tab.safe_session_id("a" * 500)) == tab.SESSION_LOG_MAX_CHARS


def test_ui_logs_do_not_contain_forged_session_lines(caplog):
    services = _build_services()
    forged = "x\n[ERROR] forged"

    with caplog.at_level(
        logging.INFO, logger="rag_parser.frontend.index_search_tab"
    ):
        tab.delete_index(services, session_id=forged, document_id=None)

    assert caplog.records, "ожидалась запись index_tab_delete"
    for record in caplog.records:
        message = record.getMessage()
        assert "\n" not in message
        assert "[ERROR] forged" not in message
