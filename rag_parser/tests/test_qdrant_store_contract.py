"""Контракт порта ``VectorStore`` на ``QdrantVectorStore`` (I3-T2, REQ-23).

Тот же миксин :class:`rag_parser.tests.vector_store_contract.VectorStoreContract`,
что и для ``InMemoryVectorStore``: локальный режим Qdrant
(``QdrantClient(":memory:")``), без Docker, сети и весов.

Payload-индексы в local mode — no-op с однократным ``UserWarning``
(RESEARCH 02 §A.6), логику фильтров это не меняет: фильтрация в local mode
идёт по тем же ``models.Filter``, что и на сервере.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip(
    "qdrant_client",
    reason="qdrant-client is not installed (embeddings extra)",
)

from qdrant_client import QdrantClient  # noqa: E402

from rag_parser.infrastructure.vector_store.qdrant import (  # noqa: E402
    QdrantVectorStore,
)
from rag_parser.tests.vector_store_contract import (  # noqa: E402
    VectorStoreContract,
)

DIMENSION = 8


def _settings(**overrides):
    """Stub-настройки: те же поля, что читает хранилище (без pydantic)."""
    values = {
        "EMBEDDING_DIM": DIMENSION,
        "QDRANT_COLLECTION": f"contract_{uuid.uuid4().hex}",
        "QDRANT_SPARSE_IDF": False,
        "QDRANT_MODE": "local",
        "QDRANT_LOCAL_PATH": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestQdrantStoreContract(VectorStoreContract):
    """Полный контракт порта на Qdrant local mode (без Docker)."""

    def make_store(self) -> QdrantVectorStore:
        # Каждый тест — своя in-memory база и своя коллекция: тесты миксина
        # независимы друг от друга и не делят состояние.
        return QdrantVectorStore(
            _settings(),
            client=QdrantClient(path=":memory:"),
        )
