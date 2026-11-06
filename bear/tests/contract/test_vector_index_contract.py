"""Contract-тест ``VectorIndex`` на InMemory и Qdrant local mode."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from qdrant_client import QdrantClient

from bear.domain.entities import CollectionSpec
from bear.domain.ports import VectorIndex
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from bear.infrastructure.vector.qdrant import QdrantVectorIndex
from bear.tests.contract.vector_index_contract import (
    make_spec,
    run_vector_index_contract,
)

BACKENDS = ("memory", "qdrant_local")


def _build(backend: str) -> tuple[VectorIndex, CollectionSpec, Callable[[], None]]:
    spec = make_spec()
    if backend == "memory":
        return InMemoryVectorIndex("contract", spec), spec, lambda: None
    client = QdrantClient(":memory:")
    index = QdrantVectorIndex(client, "contract", spec)
    return index, spec, client.close


@pytest.mark.parametrize("backend", BACKENDS)
def test_vector_index_contract(backend: str) -> None:
    index, spec, close = _build(backend)
    try:
        asyncio.run(run_vector_index_contract(index, spec))
    finally:
        close()
