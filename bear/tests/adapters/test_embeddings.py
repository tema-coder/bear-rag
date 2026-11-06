"""Infinity-адаптеры и локальные обёртки (REQ-B11)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from bear.domain.entities import ModelDescriptor, SparseVector
from bear.domain.enums import ModelRole
from bear.domain.errors import ModelUnavailableError
from bear.infrastructure.embeddings.infinity import (
    InfinityEmbeddingProvider,
    InfinityReranker,
    InfinitySparseEncoder,
)
from bear.infrastructure.embeddings.local import (
    LocalEmbeddingProvider,
    LocalReranker,
    LocalSparseEncoder,
)

DESCRIPTOR = ModelDescriptor(
    id="qwen3-embedding-0.6b",
    role=ModelRole.DENSE,
    provider="hf_transformers",
    source="hf",
)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://infinity.local",
    )


def test_dense_200_returns_vector_and_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["json"] = request.read().decode()
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]},
        )

    async def scenario() -> None:
        async with _client(handler) as client:
            provider = InfinityEmbeddingProvider(client, model="m", descriptor=DESCRIPTOR)
            assert await provider.embed("hello") == [0.1, 0.2, 0.3]

    asyncio.run(scenario())
    assert captured["path"] == "/embeddings"
    assert '"input"' in str(captured["json"])


def test_dense_5xx_raises_model_unavailable_without_url() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(503, text="http://infinity.local secret")

    async def scenario() -> None:
        async with _client(handler) as client:
            provider = InfinityEmbeddingProvider(
                client,
                model="m",
                descriptor=DESCRIPTOR,
                max_retries=1,
                retry_backoff_s=0,
            )
            with pytest.raises(ModelUnavailableError) as excinfo:
                await provider.embed("hello")
            assert "infinity.local" not in str(excinfo.value)
            assert excinfo.value.role == "dense"

    asyncio.run(scenario())
    assert attempts["count"] == 2


def test_transport_error_is_model_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    async def scenario() -> None:
        async with _client(handler) as client:
            provider = InfinityEmbeddingProvider(
                client,
                model="m",
                descriptor=DESCRIPTOR,
                max_retries=0,
            )
            with pytest.raises(ModelUnavailableError):
                await provider.embed("hello")

    asyncio.run(scenario())


def test_sparse_uses_flag_and_parses_indices_values() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        import json

        assert json.loads(request.read().decode())["sparse"] is True
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "index": 0,
                        "embedding": {"indices": [1, 5], "values": [0.5, 0.25]},
                    }
                ]
            },
        )

    async def scenario() -> None:
        async with _client(handler) as client:
            encoder = InfinitySparseEncoder(client, model="m", descriptor=DESCRIPTOR)
            assert await encoder.encode("hello") == SparseVector(
                indices=(1, 5), values=(0.5, 0.25)
            )

    asyncio.run(scenario())


def test_rerank_orders_scores_by_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/rerank"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.1},
                    {"index": 0, "relevance_score": 0.9},
                ]
            },
        )

    async def scenario() -> None:
        async with _client(handler) as client:
            reranker = InfinityReranker(client, model="m", descriptor=DESCRIPTOR)
            assert await reranker.rerank("query", ["a", "b"]) == [0.9, 0.1]
            assert await reranker.rerank("query", []) == []

    asyncio.run(scenario())


def test_invalid_response_is_model_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    async def scenario() -> None:
        async with _client(handler) as client:
            provider = InfinityEmbeddingProvider(client, model="m", descriptor=DESCRIPTOR)
            with pytest.raises(ModelUnavailableError):
                await provider.embed("hello")

    asyncio.run(scenario())


class _Resolver:
    def __init__(self) -> None:
        self.dense_calls = 0

    def descriptor(self, model_id: str) -> ModelDescriptor:
        return ModelDescriptor(
            id=model_id,
            role=ModelRole.DENSE,
            provider="stub",
            source="local_path",
            available=True,
        )

    def resolve_dense(self, model_id: str):
        self.dense_calls += 1
        return self

    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0]

    async def embed_batch(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.0, 1.0]

    def resolve_sparse(self, model_id: str):
        return self

    async def encode(self, text: str) -> SparseVector:
        return SparseVector(indices=(1,), values=(1.0,))

    async def encode_batch(self, texts):
        return [SparseVector(indices=(1,), values=(1.0,)) for _ in texts]

    async def encode_query(self, text: str) -> SparseVector:
        return SparseVector(indices=(1,), values=(1.0,))

    def resolve_reranker(self, model_id: str):
        return self

    async def rerank(self, query, passages):
        return [0.5 for _ in passages]


def test_local_adapters_are_lazy() -> None:
    resolver = _Resolver()

    async def scenario() -> None:
        embedding = LocalEmbeddingProvider(resolver, "stub")
        sparse = LocalSparseEncoder(resolver, "stub")
        reranker = LocalReranker(resolver, "stub")
        assert resolver.dense_calls == 0
        assert await embedding.embed("x") == [1.0, 0.0]
        assert resolver.dense_calls == 1
        assert await sparse.encode("x") == SparseVector(indices=(1,), values=(1.0,))
        assert await reranker.rerank("q", ["a"]) == [0.5]

    asyncio.run(scenario())
