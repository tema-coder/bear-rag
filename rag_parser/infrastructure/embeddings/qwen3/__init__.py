"""Dense-эмбеддинги Qwen3: реальный провайдер, stub и фабрика по ENV.

Публичные имена пакета:

* :class:`Qwen3EmbeddingProvider` — ``transformers``-провайдер (ленивая загрузка);
* :class:`StubEmbeddingProvider` — детерминированная заглушка для offline-тестов;
* :func:`build_embedding_provider` / :func:`reset_provider_cache` — фабрика
  с кэшем (REQ-27).

Импорт пакета не тянет ``torch``/``transformers``: они импортируются
внутри ``Qwen3EmbeddingProvider._load()`` (REQ-24).
"""

from __future__ import annotations

from rag_parser.infrastructure.embeddings.qwen3.factory import (
    build_embedding_provider,
    reset_provider_cache,
)
from rag_parser.infrastructure.embeddings.qwen3.provider import Qwen3EmbeddingProvider
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider

__all__ = [
    "Qwen3EmbeddingProvider",
    "StubEmbeddingProvider",
    "build_embedding_provider",
    "reset_provider_cache",
]
