"""Sparse-энкодеры: learned sparse (OpenSearch/SPLADE), lexical, stub, фабрика.

Публичные имена пакета:

* :class:`NeuralSparseEncoder` — ``transformers``-энкодер (ленивая загрузка,
  ``neural_sparse`` — дефолт Apache-2.0; ``splade`` — опция сравнения);
* :class:`LexicalSparseEncoder` — офлайн-энкодер на ``tiktoken``;
* :class:`StubSparseEncoder` — детерминированная заглушка для offline-тестов;
* :func:`build_sparse_encoder` / :func:`reset_sparse_cache` — фабрика с
  кэшем (REQ-27).

Импорт пакета не тянет ``torch``/``transformers``/``tiktoken``: они
импортируются только внутри ленивых методов (REQ-24, AC-6).
"""

from __future__ import annotations

from rag_parser.infrastructure.sparse.factory import (
    build_sparse_encoder,
    reset_sparse_cache,
    sparse_provider_names,
)
from rag_parser.infrastructure.sparse.lexical import LexicalSparseEncoder
from rag_parser.infrastructure.sparse.neural_sparse import NeuralSparseEncoder
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder

__all__ = [
    "LexicalSparseEncoder",
    "NeuralSparseEncoder",
    "StubSparseEncoder",
    "build_sparse_encoder",
    "reset_sparse_cache",
    "sparse_provider_names",
]
