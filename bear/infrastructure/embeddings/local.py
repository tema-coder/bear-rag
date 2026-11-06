"""Локальные модельные адаптеры — обёртки над ``ModelResolver`` (REQ-B11).

Резолвер загружает веса лениво и кэширует по одной модели на роль. Обёртки
не форсируют загрузку в момент сборки графа: первый вызов метода обращается
к резолверу, поэтому ``stand``/``dev`` поднимаются без весов.
"""

from __future__ import annotations

from collections.abc import Sequence

from bear.domain.entities import ModelDescriptor, SparseVector
from bear.domain.ports import EmbeddingProvider, Reranker, SparseEncoder

__all__ = ["LocalEmbeddingProvider", "LocalReranker", "LocalSparseEncoder"]


class _LazyProvider:
    def __init__(self, resolver, model_id: str) -> None:
        self._resolver = resolver
        self._model_id = model_id

    def info(self) -> ModelDescriptor:
        return self._resolver.descriptor(self._model_id)

    def _resolve(self):
        return self._resolver


class LocalEmbeddingProvider(_LazyProvider):
    """``EmbeddingProvider`` поверх локальной dense-модели резолвера."""

    def __init__(self, resolver, model_id: str) -> None:
        super().__init__(resolver, model_id)
        self._delegate: EmbeddingProvider | None = None

    def _provider(self) -> EmbeddingProvider:
        if self._delegate is None:
            self._delegate = self._resolver.resolve_dense(self._model_id)
        return self._delegate

    async def embed(self, text: str) -> list[float]:
        return await self._provider().embed(text)

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._provider().embed_batch(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self._provider().embed_query(text)


class LocalSparseEncoder(_LazyProvider):
    """``SparseEncoder`` поверх локальной sparse-модели резолвера."""

    def __init__(self, resolver, model_id: str) -> None:
        super().__init__(resolver, model_id)
        self._delegate: SparseEncoder | None = None

    def _provider(self) -> SparseEncoder:
        if self._delegate is None:
            self._delegate = self._resolver.resolve_sparse(self._model_id)
        return self._delegate

    async def encode(self, text: str) -> SparseVector:
        return await self._provider().encode(text)

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        return await self._provider().encode_batch(texts)

    async def encode_query(self, text: str) -> SparseVector:
        return await self._provider().encode_query(text)


class LocalReranker(_LazyProvider):
    """``Reranker`` поверх локальной rerank-модели резолвера."""

    def __init__(self, resolver, model_id: str) -> None:
        super().__init__(resolver, model_id)
        self._delegate: Reranker | None = None

    def _provider(self) -> Reranker:
        if self._delegate is None:
            self._delegate = self._resolver.resolve_reranker(self._model_id)
        return self._delegate

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        return await self._provider().rerank(query, passages)
