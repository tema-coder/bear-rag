"""Реранкер Qwen3: реальный провайдер, stub и фабрика по ENV.

Публичные имена пакета:

* :class:`Qwen3Reranker` — ``transformers``-провайдер (ленивая загрузка);
* :class:`StubReranker` — детерминированная заглушка для offline-тестов;
* :func:`build_reranker` / :func:`reset_reranker_cache` — фабрика с кэшем
  (один объект на процесс).

Импорт пакета не тянет ``torch``/``transformers``: они импортируются
внутри ``Qwen3Reranker._load()`` (REQ-24).
"""

from __future__ import annotations

from rag_parser.infrastructure.rerank.qwen3.factory import (
    build_reranker,
    reset_reranker_cache,
)
from rag_parser.infrastructure.rerank.qwen3.provider import Qwen3Reranker
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker

__all__ = [
    "Qwen3Reranker",
    "StubReranker",
    "build_reranker",
    "reset_reranker_cache",
]
