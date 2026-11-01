"""Тесты CLI ``rag_parser.scripts.index_document`` (REQ-15, AC-8, I4-T4).

Все проверки offline: реальный парсер используется только на docx-фикстуре
(кейсы успеха и идемпотентности), остальные сценарии идут через stub-парсер,
stub-провайдеры и :class:`InMemoryVectorStore`. Сеть, веса и Qdrant не нужны.

Покрываемые кейсы постановки:

1. успешная индексация docx: код 0, JSON с ``parse``/``index``/``search``,
   детерминированный ``document_id``;
2. повторный запуск идемпотентен: ``index.deleted > 0``, id совпадает (AC-2);
3. ``--search`` даёт непустые хиты (детерминированные stub dense/sparse);
4. несуществующий путь → код 2, stderr без traceback;
5. пустой документ/stub-чанкер → ``NoChunksError`` → код 5;
6. недоступное хранилище → 4, недоступная модель → 3 (секреты не утекают);
7. stdout — ровно один JSON-объект без ``HF_TOKEN``/секретов.

Дополнительно: явный ``--document-id``, невалидный UUID, неподдерживаемый
формат, битый docx, неверная пара ``--chunk-size``/``--overlap``,
``--debug`` (traceback), непредвиденная ошибка и пути argparse.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Sequence
from uuid import uuid4, uuid5

import pytest

from rag_parser.api.composition import PipelineServices
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import settings
from rag_parser.core.errors import (
    ConfigurationError,
    ModelUnavailableError,
    VectorStoreUnavailableError,
)
from rag_parser.core.interfaces import ParseResult
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.scripts import index_document

FAKE_MARKDOWN = (
    "# Раздел первый\n\n"
    "Первый абзац с достаточным количеством слов для чанкинга документа.\n\n"
    "Второй абзац тоже содержит текст про поиск и индексацию.\n"
)

SECRET = "do-not-leak-in-body"


# --------------------------------------------------------------------------- #
# Stub-граф сервисов
# --------------------------------------------------------------------------- #
class _FailingEmbedding(StubEmbeddingProvider):
    """Провайдер, падающий на батчевой индексации (кейс 6)."""

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        raise ModelUnavailableError(
            f"CUDA OOM: {SECRET}",
            role="dense",
            model_name="qwen3",
        )


class _UnavailableStore(InMemoryVectorStore):
    """Хранилище, недоступное на удалении (кейс 6)."""

    def delete(self, filters: Any) -> int:
        raise VectorStoreUnavailableError(
            f"http://qdrant-secret:6333 key={SECRET}"
        )


class _RaisingIndexer:
    """Use case, который падает заданной ошибкой до записи."""

    def __init__(self, error: BaseException) -> None:
        self._error = error

    def execute(self, **kwargs: Any) -> Any:
        raise self._error


def _build_services(
    *,
    store: InMemoryVectorStore | None = None,
    embedding: StubEmbeddingProvider | None = None,
) -> PipelineServices:
    """``PipelineServices`` на реальных настройках и stub-провайдерах."""
    actual_store = store if store is not None else InMemoryVectorStore(settings)
    actual_store.ensure_collection()
    actual_embedding = (
        embedding if embedding is not None else StubEmbeddingProvider(settings)
    )
    sparse = StubSparseEncoder(settings)
    reranker = StubReranker(settings)
    return PipelineServices(
        settings=settings,
        embedding=actual_embedding,
        sparse=sparse,
        reranker=reranker,
        store=actual_store,
        indexer=IndexDocumentService(
            actual_embedding, sparse, actual_store, settings
        ),
        searcher=SearchService(
            actual_embedding, sparse, reranker, actual_store, settings
        ),
    )


# --------------------------------------------------------------------------- #
# Stub-парсер/чанкер: быстрые сценарии без dedoc
# --------------------------------------------------------------------------- #
class _StubParser:
    format = "text"

    def parse(self, file_path: Path) -> ParseResult:
        return ParseResult(
            document_id=uuid4().hex,
            filename=Path(file_path).name,
            format=self.format,
            markdown=FAKE_MARKDOWN,
            metadata={},
            tree=None,
        )


class _EmptyChunker:
    """Чанкер без чанков — ветка ``NoChunksError`` (кейс 5)."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def chunk_architectural(self, parsed_document: Any, document_version: int = 1):
        return []


class _ExplodingChunker:
    """Чанкер, падающий непредвиденной ошибкой."""

    def __init__(self, **kwargs: Any) -> None:
        raise RuntimeError("boom")


@pytest.fixture
def text_doc(tmp_path: Path) -> Path:
    path = tmp_path / "note.txt"
    path.write_text(FAKE_MARKDOWN, encoding="utf-8")
    return path


@pytest.fixture
def stub_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Подменяет ``get_parser``: dedoc не нужен, markdown фиксирован."""
    monkeypatch.setattr(
        index_document, "get_parser", lambda filename: _StubParser()
    )


# --------------------------------------------------------------------------- #
# Кейс 1: успешный прогон на docx-фикстуре
# --------------------------------------------------------------------------- #
def test_docx_success_returns_json_with_deterministic_id(
    docx_files: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    path = docx_files["docx_headings"]
    services = _build_services()

    code = index_document.main([str(path)], services=services)

    out, err = capsys.readouterr()
    assert code == 0, err
    assert "Traceback" not in err
    payload = json.loads(out)
    assert set(payload) == {"parse", "index", "search"}
    assert payload["search"] is None

    expected_id = str(
        uuid5(index_document.DOCUMENT_NAMESPACE, str(path.resolve()))
    )
    assert payload["index"]["document_id"] == expected_id
    assert payload["parse"]["document_id"] == expected_id
    assert payload["index"]["indexed"] > 0
    assert payload["parse"]["chunks"] == payload["index"]["indexed"]
    assert payload["parse"]["filename"] == path.name
    assert payload["parse"]["format"]
    assert payload["index"]["embedded_batches"] >= 1
    assert payload["index"]["sparse_batches"] >= 1


# --------------------------------------------------------------------------- #
# Кейс 2: идемпотентность
# --------------------------------------------------------------------------- #
def test_repeat_run_is_idempotent(
    docx_files: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(docx_files["docx_headings"])
    services = _build_services()

    assert index_document.main([path], services=services) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["index"]["deleted"] == 0

    assert index_document.main([path], services=services) == 0
    second = json.loads(capsys.readouterr().out)

    assert second["index"]["document_id"] == first["index"]["document_id"]
    assert second["index"]["indexed"] == first["index"]["indexed"]
    assert second["index"]["deleted"] == first["index"]["indexed"]
    assert len(services.store._points) == second["index"]["indexed"]


# --------------------------------------------------------------------------- #
# Кейс 3: поиск после индексации
# --------------------------------------------------------------------------- #
def test_search_returns_hits(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services()

    code = index_document.main(
        [str(text_doc), "--search", "поиск индексация", "--top-k", "1", "--no-rerank"],
        services=services,
    )

    out, err = capsys.readouterr()
    assert code == 0, err
    payload = json.loads(out)
    search = payload["search"]
    assert search is not None
    assert search["query"] == "поиск индексация"
    assert search["hits"]
    assert len(search["hits"]) <= 1  # --top-k 1 после clamp
    hit = search["hits"][0]
    assert set(hit) == {"chunk_id", "score", "text"}
    assert isinstance(hit["score"], float)
    assert hit["text"]
    assert isinstance(search["total_ms"], float)


# --------------------------------------------------------------------------- #
# Ленивая сборка графа, если services не инжектирован
# --------------------------------------------------------------------------- #
def test_lazy_get_services_is_used_when_not_injected(
    text_doc: Path,
    stub_parse: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services()
    monkeypatch.setattr(
        "rag_parser.api.composition.get_services", lambda: services
    )

    code = index_document.main([str(text_doc)])

    out, err = capsys.readouterr()
    assert code == 0, err
    payload = json.loads(out)
    assert payload["index"]["indexed"] > 0
    assert len(services.store._points) == payload["index"]["indexed"]


def test_empty_search_query_returns_2(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services()

    code = index_document.main(
        [str(text_doc), "--search", ""], services=services
    )

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "query" in err
    assert "Traceback" not in err


# --------------------------------------------------------------------------- #
# Кейс 4: неверный путь
# --------------------------------------------------------------------------- #
def test_missing_path_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.docx"

    code = index_document.main([str(missing)])

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "file not found" in err
    assert "Traceback" not in err


def test_directory_path_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = index_document.main([str(tmp_path)])

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "not a regular file" in err
    assert "Traceback" not in err


# --------------------------------------------------------------------------- #
# Кейс 5: нет чанков
# --------------------------------------------------------------------------- #
def test_no_chunks_returns_5(
    text_doc: Path,
    stub_parse: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(index_document, "HybridRagChunker", _EmptyChunker)
    services = _build_services()

    code = index_document.main([str(text_doc)], services=services)

    out, err = capsys.readouterr()
    assert code == 5
    assert out == ""
    assert "no chunks" in err
    assert "Traceback" not in err


# --------------------------------------------------------------------------- #
# Кейс 6: недоступные хранилище и модель
# --------------------------------------------------------------------------- #
def test_store_unavailable_returns_4(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services(store=_UnavailableStore(settings))

    code = index_document.main([str(text_doc)], services=services)

    out, err = capsys.readouterr()
    assert code == 4
    assert out == ""
    assert "vector store unavailable" in err
    assert "Traceback" not in err
    assert SECRET not in err
    assert "qdrant-secret" not in err


def test_model_unavailable_returns_3(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services(embedding=_FailingEmbedding(settings))

    code = index_document.main([str(text_doc)], services=services)

    out, err = capsys.readouterr()
    assert code == 3
    assert out == ""
    assert "model unavailable" in err
    assert "role=dense" in err
    assert "Traceback" not in err
    assert SECRET not in err


def test_debug_prints_traceback(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services(embedding=_FailingEmbedding(settings))

    code = index_document.main(
        [str(text_doc), "--debug"], services=services
    )

    out, err = capsys.readouterr()
    assert code == 3
    assert out == ""
    # без --debug traceback не печатается (см. test_model_unavailable_returns_3);
    # с --debug это явный opt-in разработчика, поэтому traceback полный.
    assert "Traceback" in err
    assert "error: model unavailable" in err


# --------------------------------------------------------------------------- #
# Кейс 7: единственный JSON-объект и отсутствие секретов
# --------------------------------------------------------------------------- #
def test_stdout_is_single_json_object_without_secrets(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services()

    code = index_document.main([str(text_doc)], services=services)

    out, err = capsys.readouterr()
    assert code == 0, err
    decoder = json.JSONDecoder()
    payload, end = decoder.raw_decode(out)
    assert out[end:].strip() == ""  # ровно один объект, без логов до/после
    assert isinstance(payload, dict)
    assert "HF_TOKEN" not in out
    assert "hf_" not in out
    assert SECRET not in out
    assert "INFO" not in out


# --------------------------------------------------------------------------- #
# Явный id, невалидные аргументы, форматы и непредвиденные ошибки
# --------------------------------------------------------------------------- #
def test_explicit_document_id_is_used(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    explicit = uuid4()
    services = _build_services()

    code = index_document.main(
        [str(text_doc), "--document-id", str(explicit)], services=services
    )

    out, err = capsys.readouterr()
    assert code == 0, err
    payload = json.loads(out)
    assert payload["index"]["document_id"] == str(explicit)
    assert payload["parse"]["document_id"] == str(explicit)


def test_invalid_document_id_returns_2(
    text_doc: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = index_document.main(
        [str(text_doc), "--document-id", "not-a-uuid"]
    )

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "not a valid UUID" in err
    assert "Traceback" not in err


def test_invalid_document_version_returns_2(
    text_doc: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = index_document.main(
        [str(text_doc), "--document-version", "0"]
    )

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "--document-version" in err
    assert "Traceback" not in err


def test_unsupported_format_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "data.xyz"
    path.write_text("some content", encoding="utf-8")
    services = _build_services()

    code = index_document.main([str(path)], services=services)

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "Unsupported" in err
    assert "Traceback" not in err


def test_broken_docx_returns_2(
    invalid_files: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    services = _build_services()

    code = index_document.main([str(invalid_files["broken_docx"])], services=services)

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "Traceback" not in err


def test_invalid_chunk_geometry_returns_2(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = _build_services()

    code = index_document.main(
        [str(text_doc), "--chunk-size", "10", "--overlap", "10"],
        services=services,
    )

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "--chunk-size" in err
    assert "Traceback" not in err


def test_configuration_error_returns_2(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = dataclasses.replace(
        _build_services(),
        indexer=_RaisingIndexer(ConfigurationError("bad batch size")),
    )

    code = index_document.main([str(text_doc)], services=services)

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "bad batch size" in err
    assert "Traceback" not in err


def test_unexpected_error_returns_1_without_message(
    text_doc: Path,
    stub_parse: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(index_document, "HybridRagChunker", _ExplodingChunker)
    services = _build_services()

    code = index_document.main([str(text_doc)], services=services)

    out, err = capsys.readouterr()
    assert code == 1
    assert out == ""
    assert "RuntimeError" in err
    assert "boom" not in err
    assert "Traceback" not in err


def test_argparse_error_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    code = index_document.main(["--unknown-option"])

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "usage:" in err.lower()


# --------------------------------------------------------------------------- #
# Кейс 8 (I4-T6): QDRANT_API_KEY не попадает в stdout/stderr
# --------------------------------------------------------------------------- #
QDRANT_KEY = "qdrant-key-DO-NOT-LEAK-12345"


def test_qdrant_api_key_never_reaches_output(
    text_doc: Path,
    stub_parse: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Даже настроенный ключ хранилища не печатается ни при успехе, ни при сбое."""
    from pydantic import SecretStr

    monkeypatch.setenv("QDRANT_API_KEY", QDRANT_KEY)
    monkeypatch.setattr(settings, "QDRANT_API_KEY", SecretStr(QDRANT_KEY))

    success = index_document.main([str(text_doc)], services=_build_services())
    out_ok, err_ok = capsys.readouterr()
    assert success == 0, err_ok
    assert QDRANT_KEY not in out_ok
    assert QDRANT_KEY not in err_ok

    failure = index_document.main(
        [str(text_doc)],
        services=_build_services(embedding=_FailingEmbedding(settings)),
    )
    out_fail, err_fail = capsys.readouterr()
    assert failure == 3
    assert out_fail == ""
    assert QDRANT_KEY not in out_fail
    assert QDRANT_KEY not in err_fail


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_main_restores_structlog_configuration(text_doc, capsys):
    """D-01: stderr-перенаправление structlog не остаётся глобальным эффектом."""
    import structlog

    before = structlog.get_config()
    exit_code = index_document.main([str(text_doc)], services=_build_services())
    capsys.readouterr()

    assert exit_code == 0
    assert structlog.get_config()["logger_factory"] is before["logger_factory"]


def test_real_cli_stdout_is_single_json_object(docx_files, tmp_path):
    """Ручная проба постановки: stub-ENV, реальный ``get_services()``, subprocess.

    Контракт REQ-15: stdout парсится целиком как один JSON-объект. События
    ``model_loaded`` (structlog) пишутся в stderr, а не перед JSON (D-01).
    """
    path = docx_files["docx_headings"]
    env = {
        **os.environ,
        "EMBEDDING_PROVIDER": "stub",
        "SPARSE_PROVIDER": "stub",
        "RERANKER_PROVIDER": "stub",
        "VECTOR_STORE": "memory",
        "DEDOC_OUTPUT_DIR": str(tmp_path / "dedoc_output"),
        "LOG_LEVEL": "WARNING",
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "rag_parser.scripts.index_document",
            str(path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert set(payload) == {"parse", "index", "search"}
    assert payload["index"]["indexed"] > 0
    assert "model_loaded" not in completed.stdout
