"""Composition root: единственное место сборки сервисов векторного контура.

Здесь и только здесь связываются инфраструктурные реализации (провайдеры
dense/sparse/rerank, векторное хранилище) с use case-ами
:class:`IndexDocumentService` и :class:`SearchService` (REQ-13, A.8).

Инварианты:

* **F-2:** ``store.ensure_collection()`` вызывается ровно один раз — внутри
  :func:`get_services`, до создания сервисов. Сервисы и HTTP-роуты схему
  коллекции не инициализируют;
* **ленивость (REQ-25):** ``get_services()`` создаёт провайдеров, но не грузит
  веса: это делает первый ``embed``/``encode``/``rerank``. Сам импорт модуля
  ничего не строит;
* **потокобезопасный синглтон:** модульный ``_services`` + ``threading.Lock``;
  повторный вызов возвращает тот же объект, :func:`reset_services` сбрасывает
  кэш (только для тестов);
* **пригодность как FastAPI-зависимость:** :func:`get_services` вызывается без
  аргументов, поэтому подходит для ``Depends(get_services)``;
* **скоуп (R-5):** tenant/space в MVP берутся из ENV (``Settings.DEFAULT_*``) —
  авторизации в MVP нет; значения попадают в сервисы только через настройки.

Импорт модуля не тянет ``torch``/``transformers``/``numpy``/``qdrant_client``
(TECH-9, REQ-24): фабрики и реализации импортируют тяжёлые библиотеки внутри
методов, а не на уровне модуля.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from rag_parser.api.observability import log_event
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.ports import (
    EmbeddingProvider,
    Reranker,
    SparseEncoder,
    VectorStore,
)
from rag_parser.infrastructure.embeddings.qwen3.factory import (
    build_embedding_provider,
)
from rag_parser.infrastructure.rerank.qwen3.factory import build_reranker
from rag_parser.infrastructure.sparse.factory import build_sparse_encoder
from rag_parser.infrastructure.vector_store.factory import build_vector_store

__all__ = ["PipelineServices", "get_services", "reset_services"]


@dataclass(frozen=True)
class PipelineServices:
    """Собранный граф сервисов векторного контура (иммутабельный снимок).

    Attributes:
        settings: настройки, с которыми собраны провайдеры и сервисы.
        embedding: dense-провайдер (``embed``/``embed_batch``/``embed_query``).
        sparse: sparse-энкодер (``encode``/``encode_batch``/``encode_query``).
        reranker: реранкер или ``None`` — поиск работает без реранка.
        store: векторное хранилище; коллекция уже инициализирована (F-2).
        indexer: use case индексации документа (REQ-11).
        searcher: use case гибридного поиска (REQ-12).
    """

    settings: Settings
    embedding: EmbeddingProvider
    sparse: SparseEncoder
    reranker: Reranker | None
    store: VectorStore
    indexer: IndexDocumentService
    searcher: SearchService


#: Собранный граф на процесс; ``None`` — ещё не собран (или сброшен).
_services: PipelineServices | None = None

#: Защищает сборку и сброс синглтона от гонок первого запроса.
_lock = threading.Lock()


def _log_model_loaded(role: str, provider: Any) -> None:
    """Эмитит ``model_loaded`` по ``info()`` собранного провайдера (REQ-19).

    Событие фиксирует факт **сборки** провайдера в composition root и
    ``loaded`` из ``info()``. Реальная ленивая загрузка весов происходит при
    первом ``embed``/``encode``/``rerank`` — её момент будет логироваться в
    I5; здесь загрузки нет (REQ-25).

    Телеметрия не должна ронять сборку графа: если ``info()`` отказал,
    событие всё равно пишется с безопасным ``provider=<type>`` и
    ``loaded=False``.
    """
    try:
        info = provider.info()
    except Exception:  # noqa: BLE001 - телеметрия не ломает composition root
        log_event(
            "model_loaded",
            role=role,
            provider=type(provider).__name__,
            loaded=False,
        )
        return
    log_event(
        "model_loaded",
        role=info.role,
        provider=info.provider,
        model_name=info.model_name,
        revision=info.revision,
        device=info.device,
        dtype=info.dtype,
        loaded=info.loaded,
    )


def _build_services(settings: Settings) -> PipelineServices:
    """Собирает граф сервисов на заданных настройках (без кэширования).

    Порядок фиксирован: сначала провайдеры и хранилище, затем **однократная**
    инициализация схемы коллекции (F-2), затем use case-ы. После сборки
    каждого провайдера эмитится ``model_loaded`` (REQ-19) — ровно один раз
    на провайдера за жизнь графа.
    """
    embedding = build_embedding_provider()
    _log_model_loaded("dense", embedding)
    sparse = build_sparse_encoder(settings)
    _log_model_loaded("sparse", sparse)
    reranker = build_reranker()
    if reranker is not None:
        _log_model_loaded("rerank", reranker)
    store = build_vector_store(settings)
    # F-2: единственная точка вызова в приложении — здесь, до сервисов.
    store.ensure_collection()
    indexer = IndexDocumentService(embedding, sparse, store, settings)
    searcher = SearchService(embedding, sparse, reranker, store, settings)
    return PipelineServices(
        settings=settings,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        store=store,
        indexer=indexer,
        searcher=searcher,
    )


def get_services() -> PipelineServices:
    """Возвращает синглтон собранных сервисов (ленивая потокобезопасная сборка).

    Первый вызов строит граф и вызывает ``store.ensure_collection()`` ровно
    один раз; последующие возвращают тот же объект. Если сборка упала
    (``ConfigurationError``/``ModelUnavailableError``), синглтон остаётся
    пустым — следующий вызов повторит попытку, а не отдаст половину графа.

    Returns:
        :class:`PipelineServices` на глобальных настройках.
    """
    global _services
    if _services is not None:
        return _services
    with _lock:
        if _services is None:
            _services = _build_services(default_settings)
        return _services


def reset_services() -> None:
    """Сбрасывает синглтон (только для тестов и смены ENV на лету)."""
    global _services
    with _lock:
        _services = None
