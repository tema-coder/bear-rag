"""Stub-провайдеры: детерминизм и инварианты (REQ-M9)."""

from __future__ import annotations

import asyncio
import math

from bear.infrastructure.models.manifest import ModelManifest
from bear.infrastructure.models.stubs import (
    StubDenseEmbedding,
    StubReranker,
    StubSparseEncoder,
)


def _manifest(*entries: dict[str, object]) -> ModelManifest:
    return ModelManifest.model_validate({"schema_version": 1, "models": list(entries)})


def _dense(dimension: int = 16, instruction: str | None = None) -> StubDenseEmbedding:
    entry: dict[str, object] = {
        "id": "stub-dense",
        "role": "dense",
        "provider": "stub",
        "source": "local_path",
        "path": None,
        "dimension": dimension,
        "pooling": "mean",
        "normalize": True,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "internal",
        "sha256": "internal",
        "trust_remote_code": False,
        "enabled": True,
    }
    if instruction is not None:
        entry["query_instruction"] = instruction
    return StubDenseEmbedding(_manifest(entry).models[0])


def _sparse() -> StubSparseEncoder:
    entry = {
        "id": "stub-sparse",
        "role": "sparse",
        "provider": "stub",
        "source": "local_path",
        "path": None,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "internal",
        "sha256": "internal",
        "trust_remote_code": False,
        "enabled": True,
    }
    return StubSparseEncoder(_manifest(entry).models[0])


def _rerank() -> StubReranker:
    entry = {
        "id": "stub-rerank",
        "role": "rerank",
        "provider": "stub",
        "source": "local_path",
        "path": None,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "internal",
        "sha256": "internal",
        "trust_remote_code": False,
        "enabled": True,
    }
    return StubReranker(_manifest(entry).models[0])


def test_dense_stub_is_deterministic_and_normalized() -> None:
    encoder = _dense(dimension=16)
    first = asyncio.run(encoder.embed("одинаковый текст"))
    second = asyncio.run(encoder.embed("одинаковый текст"))
    other = asyncio.run(encoder.embed("другой текст"))

    assert first == second
    assert first != other
    assert len(first) == 16
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0, rel_tol=1e-9)


def test_query_instruction_changes_only_query_vector() -> None:
    encoder = _dense(instruction="find relevant passages")
    document = asyncio.run(encoder.embed("text"))
    query = asyncio.run(encoder.embed_query("text"))

    assert document != query
    assert asyncio.run(encoder.embed_batch(["a", "b"]))[0] != asyncio.run(encoder.embed("b"))


def test_sparse_stub_invariants() -> None:
    encoder = _sparse()
    vector = asyncio.run(encoder.encode("alpha beta beta gamma"))

    assert len(vector.indices) == len(vector.values)
    assert list(vector.indices) == sorted(vector.indices)
    assert all(value > 0.0 for value in vector.values)
    assert len(vector.indices) <= 256
    assert vector == asyncio.run(encoder.encode("alpha beta beta gamma"))
    assert asyncio.run(encoder.encode_query("alpha")) == asyncio.run(
        encoder.encode("alpha")
    )


def test_rerank_stub_scores_length_and_relevance() -> None:
    reranker = _rerank()
    passages = ["totally unrelated", "the query words are here", "query"]
    scores = asyncio.run(reranker.rerank("query words", passages))

    assert len(scores) == len(passages)
    assert scores[0] < scores[1]
    assert asyncio.run(reranker.rerank("query", [])) == []


def test_resolver_builds_lexical_sparse_provider_offline() -> None:
    from bear.infrastructure.models.manifest import load_manifest
    from bear.infrastructure.models.resolver import ModelResolver

    resolver = ModelResolver(load_manifest())
    encoder = resolver.resolve_sparse("lexical")
    vector = asyncio.run(encoder.encode("Alpha beta alpha"))

    assert encoder.info().loaded is True
    assert list(vector.indices) == sorted(vector.indices)
    assert all(value > 0.0 for value in vector.values)
