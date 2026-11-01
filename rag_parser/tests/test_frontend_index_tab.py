"""Тесты вкладки «Индекс / Поиск» без Streamlit-сервера (REQ-14, REQ-16).

Модуль ``rag_parser.frontend.index_search_tab`` импортируется (Streamlit как
библиотека), но ``render_tab`` в кейсах 1-6 не вызывается: проверяются чистые
функции на stub-провайдерах и :class:`InMemoryVectorStore`. Отдельный кейс 7
подменяет ``streamlit`` фейком и проверяет только маппинг ошибок в виджеты —
без запуска сервера и без traceback в выводе.

Покрываемые кейсы постановки:

1. ``models_rows`` -> 3 строки dense/sparse/rerank + Qdrant;
2. индексация и повторная индексация (идемпотентность);
3. поиск: ключи результата, сортировка хитов, усечение текста;
4. удаление точек документа и всей сессии;
5. иммутабельность входных объектов;
6. доменные ошибки (``InvalidQueryError``, ``NoChunksError``);
7. отображение ошибок без ``str(exc)``/traceback и работа при мёртвом Qdrant.
"""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest

from rag_parser.api.composition import PipelineServices
from rag_parser.api.dependencies import DocumentStore
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.core.errors import (
    InvalidQueryError,
    ModelUnavailableError,
    NoChunksError,
    VectorStoreUnavailableError,
)
from rag_parser.core.ports import RetrievalFilters
from rag_parser.frontend import index_search_tab as tab
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore

LONG_TEXT = (
    "Машинное обучение и гибридный поиск по документам: dense и sparse "
    "ветки сливаются через RRF, затем применяется реранк. "
) * 4

#: Текст, который заведомо длиннее превью хита (200 символов).
VERY_LONG_TEXT = "машинное обучение " * 40

SESSION_ID = "tab-session"
OTHER_SESSION_ID = "tab-session-other"


# --------------------------------------------------------------------------- #
# Stub-окружение (без сети, весов и Qdrant)
# --------------------------------------------------------------------------- #
class _FailingInfoProvider(StubEmbeddingProvider):
    """Провайдер, у которого ``info()`` падает (блок моделей не должен падать)."""

    def info(self):
        raise RuntimeError("hf://secret-token do-not-leak")


class _FailingEmbedding(StubEmbeddingProvider):
    """Провайдер, падающий при батчевой индексации."""

    def embed_batch(self, texts):
        raise ModelUnavailableError(
            "CUDA OOM: do-not-leak-in-ui",
            role="dense",
            model_name="qwen3",
        )


class _UnavailableStatsStore(InMemoryVectorStore):
    """Хранилище, недоступное на ``stats`` (мёртвый Qdrant)."""

    def stats(self, filters):
        raise VectorStoreUnavailableError(
            "http://qdrant-secret:6333 key=do-not-leak-in-ui"
        )


class _UnavailableSearchStore(InMemoryVectorStore):
    """Хранилище, недоступное на поиске."""

    def search_hybrid(self, *args, **kwargs):
        raise VectorStoreUnavailableError(
            "http://qdrant-secret:6333 key=do-not-leak-in-ui"
        )


def _build_services(
    *,
    store: Optional[InMemoryVectorStore] = None,
    embedding: Any = None,
    reranker: Any = "default",
) -> PipelineServices:
    actual_store = store if store is not None else InMemoryVectorStore(settings)
    actual_store.ensure_collection()
    actual_embedding = (
        embedding if embedding is not None else StubEmbeddingProvider(settings)
    )
    sparse = StubSparseEncoder(settings)
    actual_reranker = StubReranker(settings) if reranker == "default" else reranker
    return PipelineServices(
        settings=settings,
        embedding=actual_embedding,
        sparse=sparse,
        reranker=actual_reranker,
        store=actual_store,
        indexer=IndexDocumentService(actual_embedding, sparse, actual_store, settings),
        searcher=SearchService(
            actual_embedding, sparse, actual_reranker, actual_store, settings
        ),
    )


def _chunk(index: int, text: str) -> Dict[str, Any]:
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
    store: DocumentStore,
    document_id: str,
    texts: Sequence[str],
    *,
    filename: str = "doc.txt",
) -> str:
    store.add(
        {
            "document_id": document_id,
            "filename": filename,
            "format": "txt",
            "markdown": "\n\n".join(texts),
            "metadata": {},
            "chunks": [_chunk(index, text) for index, text in enumerate(texts)],
            "tree": None,
        }
    )
    return document_id


def _uuid(seed: int) -> str:
    return f"00000000-0000-4000-8000-{seed:012d}"


def _scope(session_id: str, document_id: Optional[str] = None) -> RetrievalFilters:
    return RetrievalFilters.scoped(
        session_id,
        settings.DEFAULT_TENANT_ID,
        settings.DEFAULT_SPACE_ID,
        document_id=document_id,
    )


# --------------------------------------------------------------------------- #
# 1. Модели и статус хранилища (REQ-16)
# --------------------------------------------------------------------------- #
def test_models_rows_lists_three_roles_with_store_status():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(1), [LONG_TEXT, LONG_TEXT + " два"])
    tab.index_document(
        services,
        document_id=document_id,
        session_id=settings.DEFAULT_SESSION_ID,
        document_version=1,
        document_store=documents,
    )

    rows = tab.models_rows(services)

    assert [row["role"] for row in rows] == ["dense", "sparse", "rerank"]
    for row in rows:
        assert row["model_name"]
        assert isinstance(row["loaded"], bool)
        assert row["points"] == 2
        assert row["connected"] is True
        assert "dimension" in row and "device" in row and "dtype" in row


def test_models_rows_reports_disconnected_store_without_raising():
    services = _build_services(store=_UnavailableStatsStore(settings))
    services.store.ensure_collection()

    rows = tab.models_rows(services)

    assert len(rows) == 3
    assert all(row["connected"] is False for row in rows)
    assert all(row["points"] == 0 for row in rows)


def test_models_rows_survives_broken_provider_info():
    services = _build_services(embedding=_FailingInfoProvider(settings))

    rows = tab.models_rows(services)

    assert rows[0]["role"] == "dense"
    assert rows[0]["loaded"] is False
    assert rows[0]["model_name"] is None


def test_models_rows_marks_missing_reranker():
    services = _build_services(reranker=None)

    rows = tab.models_rows(services)

    assert rows[2]["role"] == "rerank"
    assert rows[2]["provider"] is None
    assert rows[2]["loaded"] is False


# --------------------------------------------------------------------------- #
# 2. Индексация и идемпотентность
# --------------------------------------------------------------------------- #
def test_index_document_then_reindex_is_idempotent():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(
        documents, _uuid(2), [LONG_TEXT, LONG_TEXT + " два", LONG_TEXT + " три"]
    )

    first = tab.index_document(
        services,
        document_id=document_id,
        session_id=SESSION_ID,
        document_version=1,
        document_store=documents,
    )
    assert first["document_id"] == document_id
    assert first["indexed"] == 3
    assert first["deleted"] == 0
    assert first["duration_ms"] >= 0.0
    assert services.store.stats(_scope(SESSION_ID)).points == 3

    second = tab.index_document(
        services,
        document_id=document_id,
        session_id=SESSION_ID,
        document_version=2,
        document_store=documents,
    )
    assert second["indexed"] == 3
    assert second["deleted"] > 0
    assert services.store.stats(_scope(SESSION_ID)).points == 3


def test_list_documents_reads_id_filename_and_chunk_count():
    documents = DocumentStore()
    _add_document(documents, _uuid(3), [LONG_TEXT], filename="first.txt")
    _add_document(documents, _uuid(4), [LONG_TEXT, LONG_TEXT], filename="second.txt")

    rows = tab.list_documents(documents)

    assert rows == [
        {
            "document_id": _uuid(3),
            "filename": "first.txt",
            "chunks": 1,
        },
        {
            "document_id": _uuid(4),
            "filename": "second.txt",
            "chunks": 2,
        },
    ]


# --------------------------------------------------------------------------- #
# 3. Поиск
# --------------------------------------------------------------------------- #
def test_run_search_returns_sorted_hits_with_timings():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(
        documents,
        _uuid(5),
        [LONG_TEXT + " один", LONG_TEXT + " два", VERY_LONG_TEXT],
    )
    tab.index_document(
        services,
        document_id=document_id,
        session_id=SESSION_ID,
        document_version=1,
        document_store=documents,
    )

    result = tab.run_search(
        services,
        query="машинное обучение",
        session_id=SESSION_ID,
        document_id=None,
        top_k=5,
        use_rerank=True,
    )

    assert set(result) >= {
        "query",
        "hits",
        "timings",
        "top_k",
        "use_rerank",
    }
    assert result["query"] == "машинное обучение"
    assert result["hits"], "ожидались хиты"
    scores = [hit["score"] for hit in result["hits"]]
    assert scores == sorted(scores, reverse=True)
    for hit in result["hits"]:
        assert set(hit) == {
            "chunk_id",
            "score",
            "dense",
            "sparse",
            "rrf",
            "rerank",
            "text",
        }
        assert len(hit["text"]) <= tab.HIT_TEXT_PREVIEW
    assert set(result["timings"]) == {
        "embedding_ms",
        "sparse_ms",
        "search_ms",
        "rerank_ms",
        "total_ms",
    }


def test_run_search_without_rerank_still_returns_hits():
    services = _build_services(reranker=None)
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(6), [LONG_TEXT])
    tab.index_document(
        services,
        document_id=document_id,
        session_id=SESSION_ID,
        document_version=1,
        document_store=documents,
    )

    result = tab.run_search(
        services,
        query="поиск",
        session_id=SESSION_ID,
        document_id=document_id,
        top_k=3,
        use_rerank=True,
    )

    assert result["use_rerank"] is True
    assert result["hits"]
    assert all(hit["rerank"] is None for hit in result["hits"])


# --------------------------------------------------------------------------- #
# 4. Удаление индекса
# --------------------------------------------------------------------------- #
def test_delete_index_by_document_keeps_other_documents():
    services = _build_services()
    documents = DocumentStore()
    first = _add_document(documents, _uuid(7), [LONG_TEXT, LONG_TEXT + " два"])
    second = _add_document(documents, _uuid(8), [LONG_TEXT + " три"], filename="b.txt")
    for document_id in (first, second):
        tab.index_document(
            services,
            document_id=document_id,
            session_id=SESSION_ID,
            document_version=1,
            document_store=documents,
        )
    assert services.store.stats(_scope(SESSION_ID)).points == 3

    result = tab.delete_index(
        services,
        session_id=SESSION_ID,
        document_id=second,
    )

    assert result["deleted"] == 1
    assert result["document_id"] == second
    assert result["points"] == services.store.stats(_scope(SESSION_ID)).points == 2


def test_delete_index_of_whole_session_and_session_isolation():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(9), [LONG_TEXT])
    for session_id in (SESSION_ID, OTHER_SESSION_ID):
        tab.index_document(
            services,
            document_id=document_id,
            session_id=session_id,
            document_version=1,
            document_store=documents,
        )
    assert services.store.stats(_scope(SESSION_ID)).points == 1

    result = tab.delete_index(services, session_id=SESSION_ID, document_id=None)

    assert result["document_id"] is None
    assert result["deleted"] == 1
    assert result["points"] == 0
    assert services.store.stats(_scope(OTHER_SESSION_ID)).points == 1


# --------------------------------------------------------------------------- #
# 5. Иммутабельность входных объектов
# --------------------------------------------------------------------------- #
def test_state_is_frozen_and_rows_do_not_mutate_inputs():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(10), [LONG_TEXT])
    before = copy.deepcopy(documents.get(document_id))

    rows = tab.list_documents(documents)
    rows[0]["filename"] = "changed.txt"
    rows[0]["chunks"] = 0
    assert documents.get(document_id) == before
    assert tab.list_documents(documents)[0]["filename"] == before["filename"]

    model_rows = tab.models_rows(services)
    model_rows[0]["model_name"] = "hijacked"
    assert tab.models_rows(services)[0]["model_name"] != "hijacked"

    state = tab.IndexTabState(
        document_id=document_id,
        filename="doc.txt",
        session_id=SESSION_ID,
        document_version=1,
        query="запрос",
        top_k=5,
        use_rerank=True,
    )
    with pytest.raises(FrozenInstanceError):
        state.query = "другой"  # type: ignore[misc]


def test_search_truncates_preview_without_mutating_point_payload():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(11), [VERY_LONG_TEXT])
    tab.index_document(
        services,
        document_id=document_id,
        session_id=SESSION_ID,
        document_version=1,
        document_store=documents,
    )

    result = tab.run_search(
        services,
        query="машинное обучение",
        session_id=SESSION_ID,
        document_id=None,
        top_k=5,
        use_rerank=False,
    )
    assert result["hits"]
    assert all(len(hit["text"]) <= tab.HIT_TEXT_PREVIEW for hit in result["hits"])

    filters = _scope(SESSION_ID)
    stored = services.store.search_hybrid(
        tuple(services.embedding.embed_query("машинное обучение")),
        services.sparse.encode_query("машинное обучение"),
        filters,
        top_k=5,
        prefetch=5,
    )
    assert stored, "точки должны остаться в хранилище"
    assert stored[0].payload["text"] == VERY_LONG_TEXT


# --------------------------------------------------------------------------- #
# 6. Доменные ошибки
# --------------------------------------------------------------------------- #
def test_run_search_with_empty_query_raises_invalid_query():
    services = _build_services()

    with pytest.raises(InvalidQueryError):
        tab.run_search(
            services,
            query="   ",
            session_id=SESSION_ID,
            document_id=None,
            top_k=5,
            use_rerank=True,
        )


def test_index_document_without_chunks_raises_no_chunks():
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(12), [])

    with pytest.raises(NoChunksError):
        tab.index_document(
            services,
            document_id=document_id,
            session_id=SESSION_ID,
            document_version=1,
            document_store=documents,
        )
    assert services.store.stats(_scope(SESSION_ID)).points == 0


def test_index_unknown_or_invalid_document_raises_lookup_error():
    services = _build_services()
    documents = DocumentStore()
    _add_document(documents, "not-a-uuid", [LONG_TEXT])

    with pytest.raises(LookupError):
        tab.index_document(
            services,
            document_id=_uuid(13),
            session_id=SESSION_ID,
            document_version=1,
            document_store=documents,
        )
    with pytest.raises(LookupError):
        tab.index_document(
            services,
            document_id="not-a-uuid",
            session_id=SESSION_ID,
            document_version=1,
            document_store=documents,
        )


# --------------------------------------------------------------------------- #
# 7. Рендер: маппинг ошибок без traceback и работа при мёртвом Qdrant
# --------------------------------------------------------------------------- #
class _FakeStreamlit:
    """Минимальный двойник ``streamlit``: записывает вызовы, отдаёт ввод."""

    def __init__(
        self,
        *,
        pressed: Sequence[str] = (),
        text_values: Optional[Mapping[str, Any]] = None,
        checkboxes: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.pressed = set(pressed)
        self.text_values = dict(text_values or {})
        self.checkboxes = dict(checkboxes or {})
        self.calls: List[tuple[str, tuple, dict]] = []

    # --- запись ------------------------------------------------------ #
    def _record(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))

    def output(self) -> str:
        return "\n".join(str(args) for _, args, _ in self.calls)

    def names(self) -> List[str]:
        return [name for name, _, _ in self.calls]

    # --- вывод -------------------------------------------------------- #
    def subheader(self, *args, **kwargs):
        self._record("subheader", args, kwargs)

    def markdown(self, *args, **kwargs):
        self._record("markdown", args, kwargs)

    def dataframe(self, *args, **kwargs):
        self._record("dataframe", args, kwargs)

    def warning(self, *args, **kwargs):
        self._record("warning", args, kwargs)

    def error(self, *args, **kwargs):
        self._record("error", args, kwargs)

    def success(self, *args, **kwargs):
        self._record("success", args, kwargs)

    def info(self, *args, **kwargs):
        self._record("info", args, kwargs)

    def caption(self, *args, **kwargs):
        self._record("caption", args, kwargs)

    def divider(self, *args, **kwargs):
        self._record("divider", args, kwargs)

    # --- ввод --------------------------------------------------------- #
    def text_input(self, label, value=None, key=None, **kwargs):
        self._record("text_input", (label,), {"value": value, "key": key})
        return self.text_values.get(key, value)

    def number_input(
        self, label, min_value=None, max_value=None, value=None, step=None, key=None
    ):
        self._record("number_input", (label,), {"value": value, "key": key})
        return value

    def checkbox(self, label, value=False, key=None, disabled=False):
        self._record("checkbox", (label,), {"value": value, "key": key})
        return self.checkboxes.get(key, value)

    def button(self, label, **kwargs):
        self._record("button", (label,), kwargs)
        return kwargs.get("key") in self.pressed

    def selectbox(self, label, options=None, format_func=None, key=None):
        self._record("selectbox", (label,), {"options": options, "key": key})
        options = list(options or [])
        return options[0] if options else None


@pytest.fixture
def fake_st(monkeypatch) -> _FakeStreamlit:
    fake = _FakeStreamlit()
    monkeypatch.setattr(tab, "st", fake)
    return fake


def _render(monkeypatch, fake: _FakeStreamlit, services) -> None:
    monkeypatch.setattr(tab, "get_services", lambda: services)
    tab.render_tab()


def test_render_reports_errors_without_traceback_or_exception_text(
    monkeypatch, fake_st
):
    tab._report_error(NoChunksError("chunk text do-not-leak-in-ui"))
    tab._report_error(InvalidQueryError("query do-not-leak-in-ui"))
    tab._report_error(
        ModelUnavailableError(
            "weights do-not-leak-in-ui", role="dense", model_name="qwen3"
        )
    )
    tab._report_error(VectorStoreUnavailableError("do-not-leak-in-ui"))
    tab._report_error(LookupError("do-not-leak-in-ui"))
    tab._report_error(RuntimeError("do-not-leak-in-ui"))

    assert fake_st.names() == ["warning", "warning", "error", "error", "warning", "error"]
    rendered = fake_st.output()
    assert "У документа нет чанков" in rendered
    assert "Некорректный запрос" in rendered
    assert "Модель недоступна: dense" in rendered
    assert "Qdrant недоступен" in rendered
    assert "Документ не найден" in rendered
    assert "do-not-leak-in-ui" not in rendered
    assert "Traceback" not in rendered


def test_render_survives_dead_qdrant_and_disables_nothing(
    monkeypatch, fake_st
):
    services = _build_services(store=_UnavailableStatsStore(settings))
    services.store.ensure_collection()

    _render(monkeypatch, fake_st, services)

    assert "subheader" in fake_st.names()
    assert "dataframe" in fake_st.names()
    warnings = [args for name, args, _ in fake_st.calls if name == "warning"]
    assert any("Qdrant недоступен" in str(args) for args in warnings)
    assert "error" not in [name for name, _, _ in fake_st.calls if name == "error"]


def test_render_shows_services_failure_as_error(monkeypatch, fake_st):
    def _boom():
        raise RuntimeError("token=do-not-leak-in-ui")

    monkeypatch.setattr(tab, "get_services", _boom)

    tab.render_tab()

    assert fake_st.names()[-1] == "error"
    rendered = fake_st.output()
    assert "Сервисы векторного контура недоступны" in rendered
    assert "do-not-leak-in-ui" not in rendered


def test_render_index_and_search_buttons_call_services(monkeypatch, fake_st):
    services = _build_services()
    documents = DocumentStore()
    _add_document(documents, _uuid(14), [LONG_TEXT + " один", LONG_TEXT + " два"])
    monkeypatch.setattr(tab, "_default_document_store", lambda: documents)
    fake_st.pressed = {"index_run", "search_run"}
    fake_st.text_values = {"search_query": "машинное обучение", "index_session_id": SESSION_ID}
    fake_st.checkboxes = {"search_use_rerank": True}

    _render(monkeypatch, fake_st, services)

    successes = [str(args) for name, args, _ in fake_st.calls if name == "success"]
    assert any("Индексировано" in text for text in successes)
    assert "dataframe" in fake_st.names()
    captions = [str(args) for name, args, _ in fake_st.calls if name == "caption"]
    assert any("total" in text for text in captions)


def test_render_search_reports_domain_errors(monkeypatch, fake_st):
    services = _build_services(store=_UnavailableSearchStore(settings))
    services.store.ensure_collection()
    fake_st.pressed = {"search_run", "index_delete"}
    fake_st.text_values = {"search_query": "запрос"}
    fake_st.checkboxes = {"index_delete_confirm": True}
    monkeypatch.setattr(tab, "_default_document_store", lambda: DocumentStore())

    _render(monkeypatch, fake_st, services)

    assert "warning" in fake_st.names() or "error" in fake_st.names()
    rendered = fake_st.output()
    assert "do-not-leak-in-ui" not in rendered


def test_render_with_empty_session_id_warns_and_stops(monkeypatch, fake_st):
    services = _build_services()
    fake_st.text_values = {"index_session_id": "   "}

    _render(monkeypatch, fake_st, services)

    warnings = [str(args) for name, args, _ in fake_st.calls if name == "warning"]
    assert any("session_id" in text for text in warnings)
    assert "button" not in fake_st.names()


def test_render_delete_whole_session_and_search_only_document(monkeypatch, fake_st):
    services = _build_services()
    documents = DocumentStore()
    document_id = _add_document(documents, _uuid(15), [LONG_TEXT])
    tab.index_document(
        services,
        document_id=document_id,
        session_id=SESSION_ID,
        document_version=1,
        document_store=documents,
    )
    monkeypatch.setattr(tab, "_default_document_store", lambda: documents)
    fake_st.pressed = {"index_delete", "search_run"}
    fake_st.text_values = {"index_session_id": SESSION_ID, "search_query": "обучение"}
    fake_st.checkboxes = {
        "index_delete_confirm": True,
        "index_delete_only_document": False,
        "search_only_document": True,
    }

    _render(monkeypatch, fake_st, services)

    successes = [str(args) for name, args, _ in fake_st.calls if name == "success"]
    assert any("Удалено точек: 1" in text for text in successes)
    assert "info" in fake_st.names()  # пустая выдача после очистки
    assert services.store.stats(_scope(SESSION_ID)).points == 0


def test_list_documents_store_without_snapshot_returns_empty():
    """S-1: хранилище без публичного ``snapshot`` не читается через приватные поля."""

    class _OnlyGet:
        def get(self, document_id):
            return None

    assert tab.list_documents(_OnlyGet()) == []


def test_documents_snapshot_supports_stores_with_snapshot_method():
    class _WithSnapshot:
        def __init__(self, items):
            self._snapshot = items

        def snapshot(self):
            return list(self._snapshot)

        def get(self, document_id):
            return None

    store = _WithSnapshot(
        [
            {"document_id": _uuid(16), "filename": "s.txt", "chunks": [{"index": 0}]},
            {"document_id": "", "filename": "broken.txt", "chunks": []},
        ]
    )

    assert tab.list_documents(store) == [
        {"document_id": _uuid(16), "filename": "s.txt", "chunks": 1}
    ]


class _UnavailableDeleteStore(InMemoryVectorStore):
    """Хранилище, которое не может удалить точки."""

    def delete(self, filters):
        raise VectorStoreUnavailableError("key=do-not-leak-in-ui")


def test_render_accepts_injected_services(monkeypatch, fake_st):
    services = _build_services()

    def _must_not_be_called():  # pragma: no cover - инъекция сервисов
        raise AssertionError("get_services не должен вызываться")

    monkeypatch.setattr(tab, "get_services", _must_not_be_called)

    tab.render_tab(services)

    assert "subheader" in fake_st.names()
    assert "dataframe" in fake_st.names()


def test_render_index_failure_reports_error(monkeypatch, fake_st):
    services = _build_services(embedding=_FailingEmbedding(settings))
    documents = DocumentStore()
    _add_document(documents, _uuid(17), [LONG_TEXT])
    monkeypatch.setattr(tab, "_default_document_store", lambda: documents)
    fake_st.pressed = {"index_run"}
    fake_st.text_values = {"index_session_id": SESSION_ID}

    _render(monkeypatch, fake_st, services)

    errors = [str(args) for name, args, _ in fake_st.calls if name == "error"]
    assert any("Модель недоступна: dense" in text for text in errors)
    assert "do-not-leak-in-ui" not in fake_st.output()


def test_render_delete_failure_reports_error(monkeypatch, fake_st):
    services = _build_services(store=_UnavailableDeleteStore(settings))
    services.store.ensure_collection()
    documents = DocumentStore()
    _add_document(documents, _uuid(18), [LONG_TEXT])
    monkeypatch.setattr(tab, "_default_document_store", lambda: documents)
    fake_st.pressed = {"index_delete"}
    fake_st.text_values = {"index_session_id": SESSION_ID}
    fake_st.checkboxes = {"index_delete_confirm": True}

    _render(monkeypatch, fake_st, services)

    errors = [str(args) for name, args, _ in fake_st.calls if name == "error"]
    assert any("Qdrant недоступен" in text for text in errors)
    assert "do-not-leak-in-ui" not in fake_st.output()


def test_run_search_hit_row_handles_missing_text():
    """Payload без текста не роняет таблицу выдачи (обрезать нечего)."""

    class _Hit:
        chunk_id = "c1"
        score = 0.5
        dense_score = 0.4
        sparse_score = None
        rrf_score = 0.3
        rerank_score = 0.2
        payload: Dict[str, Any] = {"text": None}

    row = tab._hit_row(_Hit())

    assert row["text"] == ""
    assert row["chunk_id"] == "c1"
