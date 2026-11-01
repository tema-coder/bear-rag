"""Пакет векторного хранилища: схема, клиентский RRF и in-memory адаптер.

Публичные имена:

* :data:`PAYLOAD_INDEXES`, :data:`PAYLOAD_KEYS`, :data:`REQUIRED_PAYLOAD_KEYS`,
  :data:`DENSE_VECTOR_NAME`, :data:`SPARSE_VECTOR_NAME` — stdlib-описание
  схемы коллекции (A.2/A.3), пригодное для ``QdrantVectorStore`` (I3-T2);
* :func:`collection_spec` — иммутабельная спецификация коллекции;
* :func:`check_filters`, :func:`matches`, :func:`check_payload` — общая
  валидация скоупа/фильтров/payload для всех бэкендов (M-01, L-03);
* :func:`fuse_rrf` — единственная реализация RRF (A.5);
* :class:`InMemoryVectorStore` — реализация порта ``VectorStore`` без
  внешних зависимостей (REQ-10);
* :class:`QdrantVectorStore` — реализация на Qdrant (I3-T2); экспортируется
  **лениво** (PEP 562), чтобы импорт пакета не тянул ``qdrant_client``;
* :func:`build_vector_store` — выбор бэкенда по ``VECTOR_STORE``
  (``memory``/``qdrant``; иное — ``ConfigurationError`` без fallback).

Импорт пакета не тянет ``torch``/``transformers``/``numpy``/``qdrant_client``:
всё, что импортируется здесь, — stdlib и ``rag_parser.core`` (TECH-9, AC-6).
"""

from __future__ import annotations

from typing import Any

from rag_parser.infrastructure.vector_store.filters import (
    SCOPE_FIELDS,
    check_filters,
    check_payload,
    matches,
)
from rag_parser.infrastructure.vector_store.memory import InMemoryVectorStore
from rag_parser.infrastructure.vector_store.rrf import DEFAULT_RRF_K, fuse_rrf
from rag_parser.infrastructure.vector_store.schema import (
    DENSE_VECTOR_NAME,
    DISTANCE,
    INDEXED_PAYLOAD_KEYS,
    PAYLOAD_INDEXES,
    PAYLOAD_KEYS,
    PAYLOAD_SCHEMA_TYPES,
    REQUIRED_PAYLOAD_KEYS,
    SPARSE_VECTOR_NAME,
    CollectionSpec,
    collection_spec,
    missing_required_keys,
)

from rag_parser.infrastructure.vector_store.factory import build_vector_store

__all__ = [
    "DENSE_VECTOR_NAME",
    "DEFAULT_RRF_K",
    "DISTANCE",
    "INDEXED_PAYLOAD_KEYS",
    "PAYLOAD_INDEXES",
    "PAYLOAD_KEYS",
    "PAYLOAD_SCHEMA_TYPES",
    "QdrantVectorStore",
    "REQUIRED_PAYLOAD_KEYS",
    "SCOPE_FIELDS",
    "SPARSE_VECTOR_NAME",
    "CollectionSpec",
    "InMemoryVectorStore",
    "build_vector_store",
    "check_filters",
    "check_payload",
    "collection_spec",
    "fuse_rrf",
    "matches",
    "missing_required_keys",
]

#: Имена, которые доступны только через ``__getattr__`` (PEP 562): их модуль
#: не импортирует, чтобы ``import rag_parser.infrastructure.vector_store`` не
#: тянул ``qdrant_client`` (TECH-9, AC-6). Первый доступ импортирует адаптер и
#: кэширует результат в ``globals()``.
_LAZY_EXPORTS = frozenset({"QdrantVectorStore"})


def __getattr__(name: str) -> Any:
    """Ленивый экспорт ``QdrantVectorStore`` (PEP 562).

    Raises:
        AttributeError: имя не из ленивого набора — обычное поведение модуля.
    """
    if name in _LAZY_EXPORTS:
        from rag_parser.infrastructure.vector_store import qdrant as _qdrant

        value = getattr(_qdrant, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """``dir()`` показывает и ленивые имена (иначе IDE/REPL их не видят)."""
    return sorted(set(globals()) | _LAZY_EXPORTS)

