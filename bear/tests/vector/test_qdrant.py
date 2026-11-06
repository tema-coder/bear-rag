"""Unit-тесты Qdrant-адаптера: батчи, ошибки транспорта, ensure_collection."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from bear.domain.dto import RetrievalScope
from bear.domain.errors import (
    ConfigurationError,
    VectorStoreUnavailableError,
)
from bear.infrastructure.vector.qdrant import UPSERT_BATCH_SIZE, QdrantVectorIndex
from bear.tests.contract.vector_index_contract import (
    SPACE,
    TENANT,
    make_chunk,
    make_point,
    make_spec,
)


class RecordingClient:
    """Sync-клиент, записывающий батчи upsert."""

    def __init__(self) -> None:
        self.batches: list[list[Any]] = []

    def upsert(self, collection_name: str, *, points: list[Any], wait: bool) -> None:
        assert collection_name == "contract"
        assert wait is True
        self.batches.append(list(points))


class FailingClient:
    """Клиент с секретом в тексте ошибки: адаптер не должен его логировать."""

    def query_points(self, *_: object, **__: object) -> None:
        raise RuntimeError("https://secret.example:6333 api_key=topsecret")


def _points(count: int) -> list[Any]:
    document_id = uuid4()
    return [
        make_point(make_chunk(document_id, index, f"text {index}"))
        for index in range(count)
    ]


def test_upsert_batches_by_64() -> None:
    client = RecordingClient()
    index = QdrantVectorIndex(client, "contract", make_spec())  # type: ignore[arg-type]
    count = UPSERT_BATCH_SIZE * 2 + 2
    assert asyncio.run(index.upsert(_points(count))) == count
    assert [len(batch) for batch in client.batches] == [
        UPSERT_BATCH_SIZE,
        UPSERT_BATCH_SIZE,
        2,
    ]


def test_transport_error_is_wrapped_without_url_or_key() -> None:
    index = QdrantVectorIndex(FailingClient(), "contract", make_spec())  # type: ignore[arg-type]
    scope = RetrievalScope(tenant_id=TENANT, space_id=SPACE)
    with pytest.raises(VectorStoreUnavailableError) as info:
        asyncio.run(index.search_dense((1.0, 0.0, 0.0, 0.0), scope, 5))
    message = str(info.value)
    assert "secret" not in message
    assert "http" not in message
    assert "api_key" not in message
    assert "RuntimeError" in message


def test_ensure_collection_detects_dimension_and_sparse_mismatch() -> None:
    client = QdrantClient(":memory:")
    spec = make_spec()
    index = QdrantVectorIndex(client, "contract", spec)

    async def scenario() -> None:
        await index.ensure_collection(spec)
        with pytest.raises(ConfigurationError):
            await index.ensure_collection(replace(spec, dense_dimension=8))
        with pytest.raises(ConfigurationError):
            await index.ensure_collection(replace(spec, sparse=False))
        with pytest.raises(ConfigurationError):
            await index.ensure_collection(replace(spec, distance="Dot"))

    try:
        asyncio.run(scenario())
    finally:
        client.close()


def test_stats_returns_collection_metadata() -> None:
    client = QdrantClient(":memory:")
    spec = make_spec()
    index = QdrantVectorIndex(client, "contract", spec)
    scope = RetrievalScope(tenant_id=TENANT, space_id=SPACE)

    async def scenario() -> None:
        await index.ensure_collection(spec)
        await index.upsert(_points(2))
        stats = await index.stats(scope)
        assert stats.collection == "contract"
        assert stats.points == 2
        assert stats.dimension == 4
        assert stats.sparse is True
        assert stats.distance == "Cosine"
        assert stats.config_hash == spec.config_hash

    try:
        asyncio.run(scenario())
    finally:
        client.close()


def test_search_sparse_without_sparse_config_fails_before_query() -> None:
    client = QdrantClient(":memory:")
    spec = make_spec(sparse=False)
    index = QdrantVectorIndex(client, "contract", spec)

    async def scenario() -> None:
        await index.ensure_collection(spec)
        with pytest.raises(ConfigurationError):
            await index.search_sparse(
                make_point(make_chunk(uuid4(), 0, "x")).sparse,
                RetrievalScope(tenant_id=TENANT, space_id=SPACE),
                5,
            )

    try:
        asyncio.run(scenario())
    finally:
        client.close()
