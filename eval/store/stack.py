"""Сборка eval-контура E3: реальные провайдеры + изолированное хранилище.

Отличие от :func:`eval.harness.composition.build_smoke_stack` только в
зависимостях: dense/sparse берутся из **продовых** фабрик
(``build_embedding_provider`` / ``build_sparse_encoder``), а хранилище —
``QdrantVectorStore`` с явными ``client``/``collection`` (коллекция
``rag_eval_<config_hash>``, а не ``rag_dev``).

``Settings`` — локальный объект: глобальный ``rag_parser.core.config.settings``
не читается и не мутируется (кроме внутреннего кэша прод-фабрики dense,
которая не принимает альтернативные настройки). Копия настроек с
``QDRANT_COLLECTION=<collection>`` нужна только для корректных логов
``IndexDocumentService`` и не влияет на адрес клиента.
"""

from __future__ import annotations

from typing import Any

from eval.errors import EvalConfigError
from eval.harness.composition import EvalStack
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import EmbeddingProvider, SparseEncoder, VectorStore

__all__ = ["build_eval_stack"]


def _settings_for_collection(settings: Settings, collection: str) -> Settings:
    """Копия настроек с ``QDRANT_COLLECTION`` = имя eval-коллекции.

    ``model_copy`` не перечитывает ENV и не валидирует заново; значение —
    обычная строка, поэтому копия безопасна. Исходный объект не мутируется.
    """
    try:
        return settings.model_copy(update={"QDRANT_COLLECTION": collection})
    except AttributeError:  # pragma: no cover - не-pydantic тестовый дубль
        return settings


def build_eval_stack(
    settings: Settings,
    *,
    client: Any,
    collection: str,
    chunker: str,
    embedding: EmbeddingProvider | None = None,
    sparse: SparseEncoder | None = None,
    store: VectorStore | None = None,
) -> EvalStack:
    """Собирает ``IndexDocumentService``/``SearchService`` для eval-прогона.

    Args:
        settings: локальные настройки прогона (не глобальный синглтон).
        client: клиент Qdrant (server или ``:memory:`` в тестах).
        collection: каноничное имя ``rag_eval_<64 hex>``.
        chunker: конфиг чанкинга; входит в ``config_hash`` и проверяется
            вызывающим, здесь только валидируется непустота.
        embedding: готовый dense-провайдер; ``None`` — прод-фабрика
            ``build_embedding_provider()``.
        sparse: готовый sparse-энкодер; ``None`` — прод-фабрика
            ``build_sparse_encoder(settings)``.
        store: готовое хранилище (spy/тесты); ``None`` — ``QdrantVectorStore``
            на переданных ``client``/``collection``.

    Returns:
        :class:`EvalStack` с портами и use case-ами.

    Raises:
        ConfigurationError: пустой ``chunker`` или пустое имя коллекции.
    """
    if not isinstance(chunker, str) or not chunker:
        raise ConfigurationError("chunker must be a non-empty string")
    if not isinstance(collection, str) or not collection:
        raise ConfigurationError("collection must be a non-empty string")

    dense = embedding
    if dense is None:
        from rag_parser.infrastructure.embeddings.qwen3.factory import (
            build_embedding_provider,
        )

        dense = build_embedding_provider()
    lexical = sparse
    if lexical is None:
        from rag_parser.infrastructure.sparse.factory import build_sparse_encoder

        lexical = build_sparse_encoder(settings)

    local_settings = _settings_for_collection(settings, collection)
    vector_store = store
    if vector_store is None:
        from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

        vector_store = QdrantVectorStore(
            local_settings,
            client=client,
            collection=collection,
        )
    elif client is None:  # pragma: no cover - защита от неполного вызова
        raise EvalConfigError("client is required even with an injected store")

    return EvalStack(
        settings=local_settings,
        embedding=dense,
        sparse=lexical,
        store=vector_store,
        index_documents=IndexDocumentService(
            dense, lexical, vector_store, local_settings
        ),
        search=SearchService(dense, lexical, None, vector_store, local_settings),
    )
