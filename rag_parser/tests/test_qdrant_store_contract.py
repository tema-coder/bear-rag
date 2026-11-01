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


def _contract_tests() -> list[str]:
    """Имена тестов, объявленных самим миксином (не наследником)."""
    return sorted(
        name
        for name, value in vars(VectorStoreContract).items()
        if name.startswith("test_") and callable(value)
    )


class TestContractIsNotWeakened:
    """Миксин один и тот же: Qdrant не подменяет и не пропускает его тесты.

    Иначе «зелёный контракт» на Qdrant ничего не доказывал бы: наследник мог
    переопределить тест, пометить его skip/xfail или сузить набор.
    """

    def test_qdrant_does_not_override_contract_tests(self) -> None:
        for name in _contract_tests():
            assert getattr(TestQdrantStoreContract, name) is getattr(
                VectorStoreContract, name
            ), f"contract test {name} is overridden by the Qdrant subclass"

    def test_qdrant_has_no_skip_or_xfail_marks_on_contract(self) -> None:
        own = vars(TestQdrantStoreContract)
        forbidden = {"skip", "skipif", "xfail"}
        for name in _contract_tests():
            marks = getattr(getattr(TestQdrantStoreContract, name), "pytestmark", [])
            names = {mark.name for mark in marks}
            assert not (names & forbidden), (
                f"contract test {name} is skipped/xfailed: {sorted(names & forbidden)}"
            )
            assert name not in own, f"contract test {name} is shadowed"

    def test_same_suite_runs_on_both_backends(self) -> None:
        # Локальный импорт: имя класса в модуле заставило бы pytest собрать
        # InMemory-тесты второй раз.
        from rag_parser.tests.test_inmemory_vector_store import TestInMemoryStore

        contract = set(_contract_tests())
        for test_class in (TestInMemoryStore, TestQdrantStoreContract):
            present = {
                name
                for name in dir(test_class)
                if name.startswith("test_")
                and callable(getattr(test_class, name))
            }
            assert contract <= present, (
                f"{test_class.__name__} misses contract tests: "
                f"{sorted(contract - present)}"
            )

    def test_make_store_does_not_patch_adapter_behaviour(self) -> None:
        """``make_store`` отдаёт настоящий адаптер, а не подменённое поведение."""
        store = TestQdrantStoreContract().make_store()

        assert type(store) is QdrantVectorStore
        assert isinstance(store._client, QdrantClient)
        for name in (
            "ensure_collection",
            "upsert",
            "delete",
            "search",
            "search_hybrid",
            "stats",
        ):
            # Метод порта — собственный метод класса, не обёртка из теста.
            assert getattr(store, name).__func__ is getattr(QdrantVectorStore, name)
            assert name not in vars(store), f"{name} is patched on the instance"
