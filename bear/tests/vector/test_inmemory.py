"""Unit-тесты InMemoryVectorIndex: скоры, замена точек, ensure_collection."""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace
from uuid import uuid4

import pytest

from bear.domain.dto import RetrievalScope
from bear.domain.entities import SparseVector
from bear.domain.errors import ConfigurationError, ValidationError
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from bear.tests.contract.vector_index_contract import (
    SPACE,
    TENANT,
    make_chunk,
    make_point,
    make_spec,
)


def _scope() -> RetrievalScope:
    return RetrievalScope(tenant_id=TENANT, space_id=SPACE)


def test_zero_vectors_are_finite_and_score_zero() -> None:
    index = InMemoryVectorIndex("mem", make_spec())

    async def scenario() -> None:
        point = make_point(
            make_chunk(uuid4(), 0, "zero"),
            dense=(0.0, 0.0, 0.0, 0.0),
        )
        await index.ensure_collection(make_spec())
        await index.upsert([point])
        hits = await index.search_dense((0.0, 0.0, 0.0, 0.0), _scope(), 5)
        assert len(hits) == 1
        assert hits[0].score == 0.0
        assert math.isfinite(hits[0].score)

    asyncio.run(scenario())


def test_upsert_same_id_replaces_point() -> None:
    index = InMemoryVectorIndex("mem", make_spec())
    document_id = uuid4()

    async def scenario() -> None:
        await index.ensure_collection(make_spec())
        chunk = make_chunk(document_id, 0, "first")
        first = make_point(chunk)
        second = make_point(replace(chunk, text="second"))
        await index.upsert([first])
        await index.upsert([second])
        assert (await index.stats(_scope())).points == 1
        hits = await index.search_dense((1.0, 0.0, 0.0, 0.0), _scope(), 5)
        assert hits[0].payload["text"] == "second"

    asyncio.run(scenario())


def test_ensure_collection_is_idempotent_and_checks_mismatch() -> None:
    spec = make_spec()
    index = InMemoryVectorIndex("mem", spec)

    async def scenario() -> None:
        await index.ensure_collection(spec)
        await index.ensure_collection(spec)
        with pytest.raises(ConfigurationError):
            await index.ensure_collection(replace(spec, dense_dimension=8))
        with pytest.raises(ConfigurationError):
            await index.ensure_collection(replace(spec, sparse=False))
        with pytest.raises(ConfigurationError):
            await index.ensure_collection(replace(spec, distance="Dot"))

    asyncio.run(scenario())


def test_top_k_must_be_positive_and_sparse_empty_returns_empty() -> None:
    index = InMemoryVectorIndex("mem", make_spec())

    async def scenario() -> None:
        await index.ensure_collection(make_spec())
        with pytest.raises(ValidationError):
            await index.search_dense((1.0, 0.0, 0.0, 0.0), _scope(), 0)
        with pytest.raises(ValidationError):
            await index.search_dense((1.0, 0.0, 0.0, 0.0), _scope(), True)
        assert await index.search_sparse(SparseVector((), ()), _scope(), 5) == []

    asyncio.run(scenario())
