"""QdrantChunkRepository: parent scroll через векторный индекс."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from bear.domain.ports import VectorIndex
from bear.infrastructure.persistence.qdrant_chunks import QdrantChunkRepository
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from bear.infrastructure.vector.qdrant import QdrantVectorIndex
from bear.tests.contract.vector_index_contract import (
    SPACE,
    TENANT,
    make_chunk,
    make_point,
    make_spec,
)

BACKENDS = ("memory", "qdrant_local")


def _build(backend: str) -> tuple[VectorIndex, Callable[[], None]]:
    spec = make_spec()
    if backend == "memory":
        return InMemoryVectorIndex("contract", spec), lambda: None
    client = QdrantClient(":memory:")
    return QdrantVectorIndex(client, "contract", spec), client.close


@pytest.mark.parametrize("backend", BACKENDS)
def test_list_by_parent_returns_chunks_in_chunk_order(backend: str) -> None:
    index, close = _build(backend)
    document_id = uuid4()
    other_document = uuid4()

    points = [
        make_point(make_chunk(document_id, 2, "third", chunk_order=2)),
        make_point(make_chunk(document_id, 0, "first", chunk_order=0)),
        make_point(make_chunk(document_id, 1, "second", chunk_order=1)),
        make_point(
            make_chunk(document_id, 3, "other parent", parent_id="h_2", chunk_order=0)
        ),
        make_point(
            make_chunk(other_document, 0, "other document", chunk_order=0)
        ),
    ]

    async def scenario() -> None:
        await index.ensure_collection(make_spec())
        await index.upsert(points)
        repository = QdrantChunkRepository(
            index, tenant_id=TENANT, space_id=SPACE
        )
        chunks = await repository.list_by_parent(document_id, 1, "h_1")
        assert [chunk.text for chunk in chunks] == ["first", "second", "third"]
        assert [chunk.chunk_order for chunk in chunks] == [0, 1, 2]

    try:
        asyncio.run(scenario())
    finally:
        close()
