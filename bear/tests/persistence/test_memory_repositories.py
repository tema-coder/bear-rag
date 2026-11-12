"""Unit: in-memory репозитории проходят общий persistence-contract."""

from __future__ import annotations

import asyncio

from bear.infrastructure.persistence.memory.repositories import (
    build_memory_repositories,
)
from bear.tests.persistence.persistence_contract import run_persistence_contract


def test_memory_repositories_contract() -> None:
    asyncio.run(
        run_persistence_contract(build_memory_repositories())  # type: ignore[arg-type]
    )


def test_memory_bundle_has_all_ports() -> None:
    from bear.domain.ports import (
        ChunkRepository,
        DocumentRepository,
        IngestionJobRepository,
        SpaceMembershipRepository,
        SpaceRepository,
        SpaceRetrievalConfigRepository,
        StoredObjectRepository,
        TenantRepository,
        UserRepository,
    )

    repos = build_memory_repositories()
    assert isinstance(repos.tenant, TenantRepository)
    assert isinstance(repos.user, UserRepository)
    assert isinstance(repos.space, SpaceRepository)
    assert isinstance(repos.membership, SpaceMembershipRepository)
    assert isinstance(repos.document, DocumentRepository)
    assert isinstance(repos.job, IngestionJobRepository)
    assert isinstance(repos.chunk, ChunkRepository)
    assert isinstance(repos.retrieval_config, SpaceRetrievalConfigRepository)
    assert isinstance(repos.object, StoredObjectRepository)
