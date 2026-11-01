"""Регистрация результата разбора в ``document_store`` (I4-T5b, REQ-14/AC-7).

``process()`` в Streamlit-приложении должен писать документ в то же
хранилище, что и ``POST /api/parse``, иначе вкладка «Индекс / Поиск» после
разбора через UI показывает пустой список и кнопка «Индексировать»
недоступна.

Кейсы постановки:

1. после ``process()`` документ есть в store, ``chunks`` в store — словари,
   а в возвращаемом dict остаются объекты (старые вкладки);
2. сквозной: ``process()`` -> ``index_document()`` -> ``indexed > 0``;
3. ``list_documents()`` содержит документ (id/filename/число чанков);
4. ``import rag_parser.frontend.app`` не поднимает FastAPI (ленивый импорт).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from rag_parser.api.composition import PipelineServices
from rag_parser.api.dependencies import DocumentStore
from rag_parser.api.schemas import ChunkingType
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.frontend import index_search_tab as tab
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
SESSION_ID = "process-session"


class _Upload:
    """Минимальная замена ``st.UploadedFile`` для ``process()``."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getbuffer(self) -> bytes:
        return self._data


@pytest.fixture
def clean_store(tmp_path, monkeypatch) -> DocumentStore:
    """Изолированный store + временный каталог вывода dedoc."""
    import rag_parser.api.dependencies as dependencies

    store = DocumentStore(max_items=8)
    monkeypatch.setattr(dependencies, "document_store", store)
    monkeypatch.setattr(
        settings,
        "DEDOC_OUTPUT_DIR",
        str(tmp_path / "output" / "dedoc_results"),
    )
    return store


def _process_docx(docx_files: dict) -> dict:
    from rag_parser.frontend.app import process

    path = docx_files["docx_headings"]
    return process(
        _Upload(path.name, path.read_bytes()),
        ChunkingType.FIXED,
        200,
        20,
    )


def _build_services() -> PipelineServices:
    store = InMemoryVectorStore(settings)
    store.ensure_collection()
    embedding = StubEmbeddingProvider(settings)
    sparse = StubSparseEncoder(settings)
    reranker = StubReranker(settings)
    return PipelineServices(
        settings=settings,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        store=store,
        indexer=IndexDocumentService(embedding, sparse, store, settings),
        searcher=SearchService(embedding, sparse, reranker, store, settings),
    )


# --------------------------------------------------------------------------- #
# 1. process() регистрирует документ; чанки в store — словари
# --------------------------------------------------------------------------- #
def test_process_registers_document_with_dict_chunks(clean_store, docx_files):
    result = _process_docx(docx_files)

    stored = clean_store.get(result["document_id"])
    assert stored is not None, "process() обязан писать результат в document_store"
    assert stored["filename"] == "first.docx"
    assert stored["format"] == result["format"] == "dedoc"
    assert stored["markdown"] == result["markdown"]
    assert stored["tree"] == result["tree"]

    stored_chunks = stored["chunks"]
    assert stored_chunks, "у docx-фикстуры должны быть чанки"
    assert all(isinstance(chunk, dict) for chunk in stored_chunks)
    assert [chunk["index"] for chunk in stored_chunks] == list(
        range(len(stored_chunks))
    )

    # Обратная совместимость: в session_state уходят ОБЪЕКТЫ чанков,
    # иначе вкладки «Чанки»/«Скачать» (chunk.breadcrumb, chunk.to_dict())
    # падают с AttributeError.
    returned_chunks = result["chunks"]
    assert returned_chunks
    assert all(not isinstance(chunk, dict) for chunk in returned_chunks)
    assert all(hasattr(chunk, "to_dict") for chunk in returned_chunks)
    assert [chunk.to_dict() for chunk in returned_chunks] == stored_chunks


def test_process_does_not_mutate_stored_chunks_between_calls(clean_store, docx_files):
    first = _process_docx(docx_files)
    second = _process_docx(docx_files)

    # Новый разбор — новый document_id; старый документ в store не изменён.
    assert first["document_id"] != second["document_id"]
    assert len(clean_store) == 2
    stored_first = clean_store.get(first["document_id"])
    assert stored_first is not None
    assert stored_first["chunks"] == [
        chunk.to_dict() for chunk in first["chunks"]
    ]


# --------------------------------------------------------------------------- #
# 2. Сквозной сценарий: process() -> index_document() -> indexed > 0
# --------------------------------------------------------------------------- #
def test_process_then_index_from_store(clean_store, docx_files):
    result = _process_docx(docx_files)
    services = _build_services()

    indexed = tab.index_document(
        services,
        document_id=result["document_id"],
        session_id=SESSION_ID,
        document_version=1,
        document_store=clean_store,
    )

    assert indexed["indexed"] > 0
    assert indexed["indexed"] == len(clean_store.get(result["document_id"])["chunks"])


# --------------------------------------------------------------------------- #
# 3. Документ виден вкладке «Индекс / Поиск»
# --------------------------------------------------------------------------- #
def test_list_documents_contains_processed_document(clean_store, docx_files):
    result = _process_docx(docx_files)

    rows = tab.list_documents(clean_store)

    assert len(rows) == 1
    row = rows[0]
    assert row["document_id"] == result["document_id"]
    assert row["filename"] == "first.docx"
    assert row["chunks"] == len(clean_store.get(result["document_id"])["chunks"])
    assert row["chunks"] > 0


# --------------------------------------------------------------------------- #
# 4. Ленивость импорта: FastAPI не поднимается вместе с приложением
# --------------------------------------------------------------------------- #
def test_import_app_does_not_load_fastapi():
    code = (
        "import sys\n"
        "import rag_parser.frontend.app\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'fastapi' or name.startswith('fastapi.')\n"
        ")\n"
        "assert not loaded, loaded\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


# --------------------------------------------------------------------------- #
# 5. Повторный process() не растит store бесконечно (DOC_STORE_MAX_ITEMS)
# --------------------------------------------------------------------------- #
def test_process_keeps_document_store_bounded(tmp_path, monkeypatch, docx_files):
    """Повторный разбор того же файла не дублирует запись бесконечно.

    Каждый ``process()`` даёт новый ``document_id``, поэтому хранилище
    ограничивается ``DOC_STORE_MAX_ITEMS``: старые документы вытесняются,
    последний остаётся доступным для индексации.
    """
    import rag_parser.api.dependencies as dependencies

    store = DocumentStore(max_items=2)
    monkeypatch.setattr(dependencies, "document_store", store)
    monkeypatch.setattr(
        settings,
        "DEDOC_OUTPUT_DIR",
        str(tmp_path / "output" / "dedoc_results"),
    )

    document_ids = [_process_docx(docx_files)["document_id"] for _ in range(3)]

    assert len({*document_ids}) == 3, "каждый разбор даёт новый document_id"
    assert len(store) == 2, "store не должен превышать DOC_STORE_MAX_ITEMS"
    assert store.get(document_ids[0]) is None, "самый старый документ вытеснен"
    assert store.get(document_ids[-1]) is not None

    services = _build_services()
    indexed = tab.index_document(
        services,
        document_id=document_ids[-1],
        session_id=SESSION_ID,
        document_version=1,
        document_store=store,
    )
    assert indexed["indexed"] > 0


HEAVY_MODULES = ("torch", "transformers", "numpy", "qdrant_client")


@pytest.mark.xfail(
    strict=True,
    reason="D-02: app -> api.dependencies -> chunkers/__init__ -> chonkie тянет numpy",
)
def test_import_app_does_not_pull_heavy_modules():
    """REQ-24/TECH-9: импорт Streamlit-приложения не поднимает тяжёлые библиотеки."""
    code = (
        "import sys\n"
        "import rag_parser.frontend.app\n"
        "heavy = [name for name in %r if name in sys.modules]\n"
        "if heavy:\n"
        "    raise SystemExit('heavy modules imported: ' + ', '.join(heavy))\n"
    ) % (HEAVY_MODULES,)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


# --------------------------------------------------------------------------- #
# 6. Документ без дерева: обычный (не tree-aware) чанкинг
# --------------------------------------------------------------------------- #
def test_process_without_tree_uses_plain_chunking(clean_store, monkeypatch):
    """``process()`` на документе без дерева проходит ветку ``chunker.chunk``."""
    from rag_parser.core.interfaces import ParseResult
    from rag_parser.frontend import app as frontend_app

    class _TreeLessParser:
        def parse(self, path):
            return ParseResult(
                document_id="a" * 32,
                filename="plain.txt",
                format="txt",
                markdown=(
                    "Первый абзац про машинное обучение.\n\n"
                    "Второй абзац про поиск.\n"
                ),
                metadata={},
                chunks=None,
                tree=None,
            )

    monkeypatch.setattr(frontend_app, "get_parser", lambda name: _TreeLessParser())

    result = frontend_app.process(
        _Upload("plain.txt", b"plain text"),
        ChunkingType.FIXED,
        200,
        20,
    )

    assert result["tree"] is None
    assert result["chunks"], "текст должен разбиться на чанки"
    stored = clean_store.get(result["document_id"])
    assert stored is not None
    assert stored["chunks"]
    assert all(isinstance(chunk, dict) for chunk in stored["chunks"])
