"""Eval-composition root: сервисы прогона в одном месте (ADR-006).

Прод-``rag_parser.api.composition`` **не** используется: он собирает
глобальные настройки/синглтоны и живой Qdrant. Здесь ``Settings`` создаётся
локально, а хранилище передаётся вызывающим (smoke — ``InMemoryVectorStore``,
E3 — ``QdrantVectorStore`` из ``eval/``).

Тяжёлых импортов на уровне модуля нет: провайдеры реальных моделей
поднимаются только в ветках фабрик, которые smoke не выполняет.
"""

from __future__ import annotations

from dataclasses import dataclass

from eval.errors import EvalConfigError
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import Settings
from rag_parser.core.ports import (
    EmbeddingProvider,
    Reranker,
    SparseEncoder,
    VectorStore,
)
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store.memory import InMemoryVectorStore

__all__ = [
    "SMOKE_SETTINGS",
    "EvalStack",
    "build_smoke_stack",
    "build_stack",
    "make_smoke_settings",
]

#: Локальные настройки offline smoke. Глобальный
#: ``rag_parser.core.config.settings`` не читается и не мутируется.
SMOKE_SETTINGS: dict[str, object] = {
    "EMBEDDING_PROVIDER": "stub",
    "SPARSE_PROVIDER": "stub",
    "VECTOR_STORE": "memory",
    "EMBEDDING_DIM": 64,
    "QDRANT_COLLECTION": "rag_eval_smoke",
    "SEARCH_TOP_K": 20,
    "SEARCH_PREFETCH_LIMIT": 50,
    "RRF_K": 60,
}


@dataclass(frozen=True, slots=True)
class EvalStack:
    """Собранный контур прогона: порты + use case-ы (ADR-006)."""

    settings: Settings
    embedding: EmbeddingProvider
    sparse: SparseEncoder
    store: VectorStore
    index_documents: IndexDocumentService
    search: SearchService


def make_smoke_settings() -> Settings:
    """Локальные ``Settings`` для offline smoke (без глобального синглтона).

    Returns:
        Новый объект настроек: stub-провайдеры, in-memory store,
        ``EMBEDDING_DIM=64`` и отдельная коллекция ``rag_eval_smoke``.
    """
    return Settings(**dict(SMOKE_SETTINGS))


def _build_embedding(settings: Settings) -> EmbeddingProvider:
    """Dense-провайдер по ``EMBEDDING_PROVIDER`` (ленивый импорт qwen3)."""
    provider = str(settings.EMBEDDING_PROVIDER)
    if provider == "stub":
        return StubEmbeddingProvider(settings)
    if provider == "qwen3":
        from rag_parser.infrastructure.embeddings.qwen3.provider import (
            Qwen3EmbeddingProvider,
        )

        return Qwen3EmbeddingProvider(settings)
    raise EvalConfigError(f"unknown EMBEDDING_PROVIDER {provider!r}")


def _build_sparse(settings: Settings) -> SparseEncoder:
    """Sparse-энкодер по ``SPARSE_PROVIDER`` через продовую фабрику."""
    if str(settings.SPARSE_PROVIDER) == "stub":
        return StubSparseEncoder(settings)
    from rag_parser.infrastructure.sparse.factory import build_sparse_encoder

    return build_sparse_encoder(settings)


def build_stack(
    settings: Settings,
    store: VectorStore,
    *,
    embedding: EmbeddingProvider | None = None,
    sparse: SparseEncoder | None = None,
    reranker: Reranker | None = None,
) -> EvalStack:
    """Собирает use case-ы поверх готового хранилища (общий конструктор E3+).

    Args:
        settings: локальные настройки прогона (не глобальный синглтон).
        store: готовый ``VectorStore``; smoke передаёт in-memory, E3 — Qdrant.
        embedding: готовый dense-провайдер; ``None`` — по настройкам.
        sparse: готовый sparse-энкодер; ``None`` — по настройкам.
        reranker: реранкер; для retrieval-сетки ``None`` (REQ-7, REQ-25).

    Returns:
        :class:`EvalStack` с ``IndexDocumentService`` и ``SearchService``.
    """
    dense = embedding if embedding is not None else _build_embedding(settings)
    lexical = sparse if sparse is not None else _build_sparse(settings)
    return EvalStack(
        settings=settings,
        embedding=dense,
        sparse=lexical,
        store=store,
        index_documents=IndexDocumentService(dense, lexical, store, settings),
        search=SearchService(dense, lexical, reranker, store, settings),
    )


def build_smoke_stack(settings: Settings) -> EvalStack:
    """Offline-контур smoke: stub-провайдеры + ``InMemoryVectorStore``.

    Хранилище создаётся заново на каждый прогон, поэтому повторный вызов в
    том же процессе не добавляет точки к предыдущему прогону.
    """
    store = InMemoryVectorStore(settings)
    return build_stack(
        settings,
        store,
        embedding=StubEmbeddingProvider(settings),
        sparse=StubSparseEncoder(settings),
        reranker=None,
    )
