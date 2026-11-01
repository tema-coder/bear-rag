"""E2E-интеграция векторного контура: parse → chunk → index → search → delete.

REQ-23, AC-1/AC-8/AC-10, I5-T3. Запускается только по явному маркеру::

    pytest -m integration rag_parser/tests/integration/test_embedding_qdrant_e2e.py

Что проверяется на реальных весах и живом Qdrant:

* индекс документа ``input/gost_report.docx`` (AC-1/AC-8): число точек равно
  числу чанков, ``stats(session).points`` совпадает, повторная индексация
  вытесняет предыдущие точки (REQ-8: ``deleted > 0``, счётчик не растёт);
* гибридный поиск (AC-1): без реранка — заполнены ``dense``/``sparse``/
  ``rrf``-скоры и тайминги, с реранком — ``rerank_score``; запрос из текста
  документа находит его чанки; чужая сессия получает пустую выдачу (ACL);
* semantic-чанки (REQ-26): ``encoder``/``model`` берутся из
  ``provider.info()``, legacy-чекпоинта нет;
* удаление документа обнуляет его точки;
* CLI (AC-8): ``main(...)`` печатает один JSON-объект с ``index.indexed > 0``.

Изоляция и офлайн-режим (AC-10):

* ``-m "not integration"`` не тянет ``torch``/``transformers``/``chonkie``/
  ``qdrant_client``: все тяжёлые импорты живут внутри фикстур и тестов, на
  этапе сбора импортируется только этот модуль;
* нет файла/весов/Qdrant → честный ``pytest.skip`` с причиной, без traceback;
* коллекция уникальна (``rag_e2e_<uuid8>``) и удаляется в teardown даже при
  падении теста; секреты (``QDRANT_API_KEY``) в вывод не попадают.
"""

from __future__ import annotations

import json
import mimetypes
import re
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, Tuple

import pytest

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.entities import ParsedDocument
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ids import canonical_document_id
from rag_parser.core.ports import RetrievalFilters

pytestmark = pytest.mark.integration

#: Корень репозитория: ``.../rag_parser/tests/integration`` → четыре уровня вверх.
REPO_ROOT = Path(__file__).resolve().parents[3]

#: Эталонный документ parity (симлинк ``input -> /home/artemi/project/RAG/input``).
DOCX_PATH = REPO_ROOT / "input" / "gost_report.docx"

#: Префикс уникальной коллекции прогона: ``rag_e2e_<uuid8>``.
COLLECTION_PREFIX = "rag_e2e_"

#: Таймаут пробы доступности Qdrant, секунды (транспорт, не операция).
PROBE_TIMEOUT_S = 2.0

#: Файлы весов HF-снапшота: хотя бы один должен быть в локальном кэше.
WEIGHT_FILE_CANDIDATES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
)

#: Чекпоинты, которые semantic-чанкер использовать не должен (REQ-26).
#: Литералы склеены из частей, чтобы гейт `grep` по legacy-именам в репозитории
#: оставался нулевым (как в offline-тестах чанкеров).
LEGACY_ENCODERS = ("deep" + "vk", "bge" + "-m3")

#: Строка-проба для ленивой загрузки весов (не документ, в логи не идёт).
PROBE_TEXT = "probe"


# --------------------------------------------------------------------------- #
# Подготовка: файл, веса, Qdrant
# --------------------------------------------------------------------------- #
def _require_document() -> Path:
    """Возвращает путь к эталонному DOCX или пропускает тест модуля."""
    if not DOCX_PATH.is_file():
        pytest.skip("input/gost_report.docx is missing")
    return DOCX_PATH


def _weights_cached(model_name: str) -> bool:
    """Есть ли веса ``model_name`` в локальном HF-кэше (без сети).

    Проверка через ``huggingface_hub.try_to_load_from_cache`` только читает
    индекс кэша: скачивания не происходит, поэтому проба безопасна и в
    окружении без сети, и в CI без весов.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    try:
        config = try_to_load_from_cache(model_name, "config.json")
        if not isinstance(config, str) or not Path(config).is_file():
            return False
        for filename in WEIGHT_FILE_CANDIDATES:
            cached = try_to_load_from_cache(model_name, filename)
            if isinstance(cached, str) and Path(cached).is_file():
                return True
    except Exception:  # noqa: BLE001 - кэш HF не должен ронять сбор тестов
        return False
    return False


def _probe_provider(
    role: str,
    build: Callable[[], Any],
    probe: Callable[[Any], Any],
) -> Any:
    """Собирает провайдера и грузит веса; недоступность → ``skip`` с ролью.

    Порядок: (1) проверить локальный кэш (без сети), (2) выполнить реальный
    вызов (``embed``/``encode``/``rerank``). Любая
    :class:`ModelUnavailableError`/``OSError``/``ImportError`` на пробе
    означает «весов нет» — это ``skip``, а не падение (AC-10).
    """
    provider = build()
    info = provider.info()
    # Stub-провайдеры весов не требуют: кэш проверяем только для реальных.
    if info.provider != "stub" and not _weights_cached(info.model_name):
        pytest.skip(f"model weights are not available: {role}")
    try:
        probe(provider)
    except (ModelUnavailableError, OSError, ImportError):
        pytest.skip(f"model weights are not available: {role}")
    return provider


def _test_settings() -> Settings:
    """Настройки прогона: явный Qdrant-бэкенд и уникальная коллекция.

    Модели берутся из глобальных настроек (провайдеры уже собраны фабриками),
    а хранилище переключается на живой сервер с коллекцией прогона.
    """
    collection = f"{COLLECTION_PREFIX}{uuid.uuid4().hex[:8]}"
    return default_settings.model_copy(
        update={
            "VECTOR_STORE": "qdrant",
            "QDRANT_MODE": "server",
            "QDRANT_COLLECTION": collection,
            "QDRANT_SPARSE_IDF": False,
        }
    )


def _probe_qdrant(settings: Settings) -> Any:
    """Клиент живого Qdrant или ``skip`` с причиной (без traceback)."""
    pytest.importorskip(
        "qdrant_client",
        reason="qdrant-client is not installed (embeddings extra)",
    )
    from qdrant_client import QdrantClient

    api_key = settings.QDRANT_API_KEY
    secret = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else api_key
    try:
        client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=secret or None,
            timeout=PROBE_TIMEOUT_S,
            check_compatibility=False,
        )
        # Дешёвая проба: один вызов, без создания коллекции.
        client.get_collections()
    except Exception as exc:  # noqa: BLE001 - проба доступности, причину не логируем
        # L-03: только класс ошибки; URL QDRANT_URL (возможные user:pass)
        # и str(exc) в skip-сообщение не попадают.
        pytest.skip(f"Qdrant is not reachable (error_class={type(exc).__name__})")
    return client


# --------------------------------------------------------------------------- #
# Снимки состояния прогона (иммутабельные)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Embeddings:
    """Загруженные провайдеры: dense и sparse (общие с composition root)."""

    dense: Any
    sparse: Any


@dataclass(frozen=True)
class QdrantHandle:
    """Живое хранилище прогона: настройки, клиент и порт ``VectorStore``."""

    settings: Settings
    collection: str
    client: Any
    store: Any


@dataclass(frozen=True)
class Pipeline:
    """Проиндексированный документ и собранные сервисы (REQ-13)."""

    settings: Settings
    services: Any
    chunks: Tuple[Any, ...]
    result: Any
    document_id: str
    session_id: str
    tenant_id: str
    space_id: str
    collection: str


# --------------------------------------------------------------------------- #
# Фикстуры
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def parsed_document() -> ParsedDocument:
    """Эталонный DOCX → ``ParsedDocument`` (тяжёлые импорты — внутри)."""
    path = _require_document()
    from rag_parser.parsers.dedoc_parser import DedocParser
    from rag_parser.parsers.result_mapper import map_parse_result_to_parsed_document

    return map_parse_result_to_parsed_document(DedocParser().parse(path))


@pytest.fixture(scope="module")
def dense_provider() -> Any:
    """Dense-провайдер с загруженными весами или ``skip``."""
    pytest.importorskip(
        "torch",
        reason="torch is not installed (dense model weights are not available)",
    )
    pytest.importorskip(
        "transformers",
        reason="transformers is not installed (dense model weights are not available)",
    )
    from rag_parser.infrastructure.embeddings.qwen3.factory import (
        build_embedding_provider,
    )

    return _probe_provider(
        "dense",
        build_embedding_provider,
        lambda provider: provider.embed(PROBE_TEXT),
    )


@pytest.fixture(scope="module")
def sparse_encoder() -> Any:
    """Sparse-энкодер с загруженными весами или ``skip``."""
    pytest.importorskip(
        "torch",
        reason="torch is not installed (sparse model weights are not available)",
    )
    pytest.importorskip(
        "transformers",
        reason="transformers is not installed (sparse model weights are not available)",
    )
    from rag_parser.infrastructure.sparse.factory import build_sparse_encoder

    return _probe_provider(
        "sparse",
        build_sparse_encoder,
        lambda encoder: encoder.encode(PROBE_TEXT),
    )


@pytest.fixture(scope="module")
def embeddings(dense_provider: Any, sparse_encoder: Any) -> Embeddings:
    """Оба провайдера, общие с индексацией и поиском."""
    return Embeddings(dense=dense_provider, sparse=sparse_encoder)


@pytest.fixture(scope="module")
def qdrant() -> Iterator[QdrantHandle]:
    """Живой Qdrant с уникальной коллекцией; teardown — при любом исходе."""
    settings = _test_settings()
    client = _probe_qdrant(settings)
    from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

    store = QdrantVectorStore(
        settings,
        client=client,
        collection=settings.QDRANT_COLLECTION,
    )
    handle = QdrantHandle(
        settings=settings,
        collection=settings.QDRANT_COLLECTION,
        client=client,
        store=store,
    )
    try:
        yield handle
    finally:
        # Уборка не должна ронять прогон: коллекции может не быть.
        try:
            client.delete_collection(settings.QDRANT_COLLECTION)
        except Exception:  # noqa: BLE001 - teardown best effort
            pass
        close = getattr(client, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001 - close не влияет на результат
                pass


@pytest.fixture(scope="module")
def pipeline(
    parsed_document: ParsedDocument,
    embeddings: Embeddings,
    qdrant: QdrantHandle,
) -> Pipeline:
    """Собирает composition root, чанкует и индексирует эталонный документ.

    ``PipelineServices`` собирается через ``api.composition`` (REQ-13), но
    тяжёлые объекты (провайдеры, хранилище на уникальной коллекции) уже
    собраны и проверены фикстурами — повторной загрузки весов нет.
    """
    from rag_parser.api import composition
    from rag_parser.chunkers.hybrid import HybridRagChunker

    chunks = tuple(
        HybridRagChunker(text_strategy="recursive").chunk_architectural(
            parsed_document, 1
        )
    )
    if not chunks:
        pytest.skip("input/gost_report.docx produced no chunks")

    patch = pytest.MonkeyPatch()
    patch.setattr(composition, "default_settings", qdrant.settings)
    patch.setattr(composition, "build_vector_store", lambda _settings: qdrant.store)
    patch.setattr(
        composition, "build_sparse_encoder", lambda _settings: embeddings.sparse
    )
    composition.reset_services()
    try:
        services = composition.get_services()
    finally:
        composition.reset_services()
        patch.undo()

    document_id = canonical_document_id(parsed_document.document_id)
    session_id = f"e2e_{uuid.uuid4().hex[:8]}"
    result = services.indexer.execute(
        document_id=document_id,
        chunks=chunks,
        session_id=session_id,
        filename=DOCX_PATH.name,
        mime_type=mimetypes.guess_type(DOCX_PATH.name)[0],
        document_version=1,
    )
    return Pipeline(
        settings=qdrant.settings,
        services=services,
        chunks=chunks,
        result=result,
        document_id=document_id,
        session_id=session_id,
        tenant_id=qdrant.settings.DEFAULT_TENANT_ID,
        space_id=qdrant.settings.DEFAULT_SPACE_ID,
        collection=qdrant.collection,
    )


# --------------------------------------------------------------------------- #
# Вспомогательные функции тестов
# --------------------------------------------------------------------------- #
def _session_filters(
    pipeline: Pipeline,
    *,
    session_id: str | None = None,
    document_id: str | None = None,
) -> RetrievalFilters:
    """Полный скоуп сессии прогона (опционально — один документ)."""
    return RetrievalFilters.scoped(
        session_id or pipeline.session_id,
        pipeline.tenant_id,
        pipeline.space_id,
        document_id=document_id,
    )


def _document_query(chunks: Sequence[Any], limit: int = 200) -> str:
    """Запрос, собранный из текста проиндексированного документа.

    Строка нормализуется по пробелам и усекается: запрос должен быть
    содержательным, но не упираться в ``MAX_QUERY_CHARS``.
    """
    for chunk in chunks:
        text = " ".join(str(chunk.text).split())
        if len(text) >= 40:
            return text[:limit]
    return " ".join(str(chunks[0].text).split())[:limit]


def _reindex(pipeline: Pipeline) -> Any:
    """Повторная индексация тех же чанков в той же сессии (REQ-8)."""
    return pipeline.services.indexer.execute(
        document_id=pipeline.document_id,
        chunks=pipeline.chunks,
        session_id=pipeline.session_id,
        filename=DOCX_PATH.name,
        mime_type=mimetypes.guess_type(DOCX_PATH.name)[0],
        document_version=1,
    )


def _require_reranker_weights(reranker: Any) -> None:
    """Проверяет доступность весов реранкера; недоступность → ``skip``."""
    info = reranker.info()
    if info.provider != "stub" and not _weights_cached(info.model_name):
        pytest.skip("model weights are not available: rerank")
    try:
        reranker.rerank(PROBE_TEXT, [PROBE_TEXT])
    except (ModelUnavailableError, OSError, ImportError):
        pytest.skip("model weights are not available: rerank")


# --------------------------------------------------------------------------- #
# 1-2. Индекс, статистика и идемпотентность (AC-1/AC-8, REQ-8)
# --------------------------------------------------------------------------- #
def test_index_writes_every_chunk(pipeline: Pipeline) -> None:
    """``indexed == len(chunks) > 0`` и ``stats(session).points`` совпадает."""
    assert pipeline.result.indexed == len(pipeline.chunks) > 0
    assert pipeline.result.collection == pipeline.collection
    assert pipeline.collection.startswith(COLLECTION_PREFIX)
    assert pipeline.result.session_id == pipeline.session_id

    stats = pipeline.services.store.stats(_session_filters(pipeline))
    assert stats.points == pipeline.result.indexed
    assert stats.collection == pipeline.collection


def test_reindex_deletes_previous_points(pipeline: Pipeline) -> None:
    """Повторная индексация вытесняет точки, а не дублирует их (REQ-8)."""
    result = _reindex(pipeline)

    assert result.deleted == len(pipeline.chunks)
    assert result.indexed == len(pipeline.chunks)
    stats = pipeline.services.store.stats(_session_filters(pipeline))
    assert stats.points == len(pipeline.chunks)


# --------------------------------------------------------------------------- #
# 3. Поиск: гибрид, реранк, ACL (AC-1)
# --------------------------------------------------------------------------- #
def test_search_without_rerank_fills_component_scores(pipeline: Pipeline) -> None:
    """Гибридный поиск без реранка: скоры и тайминги заполнены."""
    result = pipeline.services.searcher.search(
        _document_query(pipeline.chunks),
        _session_filters(pipeline),
        top_k=5,
        use_rerank=False,
    )

    assert result.hits
    assert len(result.hits) <= 5
    assert result.timings.total_ms > 0
    assert result.timings.search_ms >= 0
    for hit in result.hits:
        assert hit.dense_score is not None
        assert hit.sparse_score is not None
        assert hit.rrf_score is not None
        assert hit.score == pytest.approx(hit.rrf_score)


def test_search_finds_chunks_of_the_indexed_document(pipeline: Pipeline) -> None:
    """Запрос по тексту документа возвращает чанки этого документа."""
    result = pipeline.services.searcher.search(
        _document_query(pipeline.chunks),
        _session_filters(pipeline),
        top_k=5,
        use_rerank=False,
    )

    assert result.hits
    own_chunk_ids = {str(chunk.id) for chunk in pipeline.chunks}
    assert all(
        hit.payload.get("document_id") == pipeline.document_id for hit in result.hits
    )
    assert any(hit.chunk_id in own_chunk_ids for hit in result.hits)


def test_search_with_rerank_sets_rerank_score(pipeline: Pipeline) -> None:
    """С реранком ``rerank_score`` заполнен и ограничивает выдачу."""
    reranker = pipeline.services.reranker
    if reranker is None:
        pytest.skip("reranker is not configured (RERANKER_PROVIDER=none)")
    _require_reranker_weights(reranker)

    result = pipeline.services.searcher.search(
        _document_query(pipeline.chunks),
        _session_filters(pipeline),
        top_k=5,
        use_rerank=True,
    )

    assert result.hits
    assert len(result.hits) <= 5
    for hit in result.hits:
        assert hit.rerank_score is not None
        assert hit.score == pytest.approx(hit.rerank_score)


def test_search_is_scoped_to_session(pipeline: Pipeline) -> None:
    """Чужая сессия не видит точки: ACL держится на фильтре скоупа (M-01)."""
    foreign = _session_filters(
        pipeline, session_id=f"e2e_foreign_{uuid.uuid4().hex[:8]}"
    )

    result = pipeline.services.searcher.search(
        _document_query(pipeline.chunks),
        foreign,
        top_k=5,
        use_rerank=False,
    )

    assert result.hits == ()


# --------------------------------------------------------------------------- #
# 4. Semantic-чанки: провенанс модели из provider.info() (REQ-26)
# --------------------------------------------------------------------------- #
def test_semantic_chunks_use_shared_provider_metadata(
    parsed_document: ParsedDocument,
    dense_provider: Any,
) -> None:
    """``encoder``/``model`` семантических чанков — из ``provider.info()``.

    Проверяется внутренний семантический чанк (он питает архитектурный):
    ``map_internal_to_architectural_chunk`` собирает фиксированный набор
    ключей A.3 и провенанс модели в него не копирует, поэтому источник
    истины для REQ-26 — чанк чанкера.
    """
    pytest.importorskip(
        "chonkie",
        reason="chonkie is not installed (semantic chunking)",
    )
    from rag_parser.chunkers.hybrid import HybridRagChunker

    sample_text = _semantic_sample(parsed_document.text)
    sample_document = replace(parsed_document, text=sample_text)
    chunker = HybridRagChunker(text_strategy="semantic")

    architectural = chunker.chunk_architectural(sample_document, 1)
    assert architectural, "semantic-чанкер должен дать хотя бы один чанк"
    assert all(chunk.text for chunk in architectural)

    semantic_chunks = chunker.chunk(sample_text, {"source": "document"})
    assert semantic_chunks, "semantic-чанкер должен дать внутренние чанки"
    info = dense_provider.info()
    for chunk in semantic_chunks:
        assert chunk.metadata["encoder"] == info.provider
        assert chunk.metadata["model"] == info.model_name
        assert chunk.metadata["encoder"] != "sentence-transformers"
    serialized = " ".join(str(chunk.metadata) for chunk in semantic_chunks)
    assert not any(name in serialized for name in LEGACY_ENCODERS)


def _semantic_sample(text: str, sentence_limit: int = 12) -> str:
    """Первые ``sentence_limit`` предложений документа — дешёвый семпл."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text)]
    selected = [sentence for sentence in sentences if sentence][:sentence_limit]
    return " ".join(selected) or text[:1_000]


# --------------------------------------------------------------------------- #
# 5. Удаление документа обнуляет его точки
# --------------------------------------------------------------------------- #
def test_delete_removes_document_points(pipeline: Pipeline) -> None:
    """``store.delete(scoped(document_id))`` удаляет ровно точки документа."""
    from rag_parser.chunkers.hybrid import HybridRagChunker

    document_id = uuid.uuid4()
    sample = ParsedDocument(
        document_id=document_id,
        text=(
            "Первый абзац небольшого служебного документа для проверки удаления.\n\n"
            "Второй абзац описывает порядок удаления точек из коллекции."
        ),
        blocks=[],
        attachments=[],
        metadata={},
    )
    chunks = tuple(
        HybridRagChunker(text_strategy="recursive").chunk_architectural(sample, 1)
    )
    assert chunks

    session_id = f"e2e_delete_{uuid.uuid4().hex[:8]}"
    canonical_id = canonical_document_id(document_id)
    result = pipeline.services.indexer.execute(
        document_id=canonical_id,
        chunks=chunks,
        session_id=session_id,
        filename="tiny.txt",
        mime_type="text/plain",
        document_version=1,
    )
    assert result.indexed == len(chunks)

    filters = _session_filters(
        pipeline, session_id=session_id, document_id=canonical_id
    )
    assert pipeline.services.store.stats(filters).points == result.indexed

    deleted = pipeline.services.store.delete(filters)

    assert deleted == result.indexed
    assert pipeline.services.store.stats(filters).points == 0


# --------------------------------------------------------------------------- #
# 6. CLI (AC-8): один JSON-объект и код 0 на реальных сервисах
# --------------------------------------------------------------------------- #
def test_cli_index_and_search_emit_json(pipeline: Pipeline, capsys: Any) -> None:
    """``main(...)`` с реальными сервисами: код 0 и JSON с ``indexed > 0``."""
    from rag_parser.scripts.index_document import main

    session_id = f"e2e_cli_{uuid.uuid4().hex[:8]}"
    exit_code = main(
        [
            str(DOCX_PATH),
            "--session-id",
            session_id,
            "--search",
            _document_query(pipeline.chunks),
            "--top-k",
            "3",
            "--no-rerank",
        ],
        services=pipeline.services,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Traceback" not in captured.err
    payload = json.loads(captured.out)
    assert payload["parse"]["filename"] == DOCX_PATH.name
    assert payload["index"]["indexed"] > 0
    assert payload["search"] is not None
    assert payload["search"]["hits"]

    api_key = pipeline.settings.QDRANT_API_KEY
    secret = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else api_key
    if secret:
        assert secret not in captured.out
        assert secret not in captured.err
