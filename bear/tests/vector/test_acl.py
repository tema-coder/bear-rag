"""ACL-инварианты векторных адаптеров (REQ-R10)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from bear.domain.dto import RetrievalScope
from bear.domain.entities import CollectionSpec, SparseVector
from bear.domain.errors import ConfigurationError
from bear.domain.ports import VectorIndex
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


def _build(backend: str) -> tuple[VectorIndex, CollectionSpec, Callable[[], None]]:
    spec = make_spec()
    if backend == "memory":
        return InMemoryVectorIndex("contract", spec), spec, lambda: None
    client = QdrantClient(":memory:")
    return QdrantVectorIndex(client, "contract", spec), spec, client.close


class ExplodingClient:
    """Клиент, который падает при любом обращении (ACL должен остановить раньше)."""

    def __getattr__(self, name: str) -> Callable[..., None]:
        def _boom(*_: object, **__: object) -> None:
            raise AssertionError(f"vector store was called: {name}")

        return _boom


def _tampered_scope(**overrides: object) -> RetrievalScope:
    scope = RetrievalScope(tenant_id=TENANT, space_id=SPACE)
    for key, value in overrides.items():
        object.__setattr__(scope, key, value)
    return scope


def _assert_scope_guard(index: VectorIndex) -> None:
    async def scenario() -> None:
        document_id = uuid4()
        for scope in (
            _tampered_scope(space_id=""),
            _tampered_scope(tenant_id=" "),
        ):
            with pytest.raises(ConfigurationError):
                await index.search_dense((1.0, 0.0, 0.0, 0.0), scope, 5)
            with pytest.raises(ConfigurationError):
                await index.search_sparse(SparseVector((1,), (1.0,)), scope, 5)
            with pytest.raises(ConfigurationError):
                await index.scroll_by_parent(scope, document_id, 1, "h_1")
            with pytest.raises(ConfigurationError):
                await index.delete_by_document(scope, document_id, 1)
            with pytest.raises(ConfigurationError):
                await index.stats(scope)

    asyncio.run(scenario())


def test_empty_scope_fails_before_qdrant_call() -> None:
    index = QdrantVectorIndex(ExplodingClient(), "contract", make_spec())  # type: ignore[arg-type]
    _assert_scope_guard(index)


def test_empty_scope_fails_before_inmemory_work() -> None:
    _assert_scope_guard(InMemoryVectorIndex("contract", make_spec()))


@pytest.mark.parametrize("backend", BACKENDS)
def test_delete_by_document_is_tenant_and_space_scoped(backend: str) -> None:
    index, spec, close = _build(backend)
    document_id = uuid4()

    async def scenario() -> None:
        await index.ensure_collection(spec)
        point_own = make_point(
            make_chunk(document_id, 0, "own"),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        point_other_tenant = make_point(
            make_chunk(document_id, 1, "other tenant"),
            tenant_id="tenant-b",
            space_id=SPACE,
        )
        point_other_space = make_point(
            make_chunk(document_id, 2, "other space"),
            tenant_id=TENANT,
            space_id="space-other",
        )
        await index.upsert([point_own, point_other_tenant, point_other_space])

        scope = RetrievalScope(tenant_id=TENANT, space_id=SPACE)
        assert await index.delete_by_document(scope, document_id, 1) == 1
        assert (await index.stats(scope)).points == 0
        assert (
            await index.stats(
                RetrievalScope(tenant_id="tenant-b", space_id=SPACE)
            )
        ).points == 1
        assert (
            await index.stats(
                RetrievalScope(tenant_id=TENANT, space_id="space-other")
            )
        ).points == 1
        # Документ уже удалён в этом скоупе.
        assert await index.delete_by_document(scope, document_id, 1) == 0

    try:
        asyncio.run(scenario())
    finally:
        close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_document_scope_conflict_is_configuration_error(backend: str) -> None:
    index, spec, close = _build(backend)
    first_document = uuid4()
    second_document = uuid4()

    async def scenario() -> None:
        await index.ensure_collection(spec)
        scope = RetrievalScope(
            tenant_id=TENANT,
            space_id=SPACE,
            document_id=first_document,
            document_version=1,
        )
        with pytest.raises(ConfigurationError):
            await index.scroll_by_parent(scope, second_document, 1, "h_1")
        with pytest.raises(ConfigurationError):
            await index.delete_by_document(scope, second_document, 1)

    try:
        asyncio.run(scenario())
    finally:
        close()
