"""Общий contract-тест in-memory и PostgreSQL репозиториев (REQ-B7).

Сценарии: CRUD, soft delete, unique checksum в space, unique active job,
claim_next, порядок ``list_by_parent``/``list_by_document_version``,
retrieval-config upsert. Contract вызывается в unit-тесте для in-memory и в
integration-тесте для PostgreSQL.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID, uuid4

import pytest

from bear.domain.entities import (
    Chunk,
    Document,
    IngestionJob,
    Space,
    SpaceMembership,
    SpaceRetrievalConfig,
    StoredObject,
    Tenant,
    User,
)
from bear.domain.enums import (
    ContentBlockType,
    DocumentStatus,
    IngestionJobStatus,
    ParentKind,
    Role,
)
from bear.domain.errors import ConflictError, NotFoundError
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

__all__ = ["PersistenceRepositories", "run_persistence_contract"]


class SpaceRepositoryWithCreate(SpaceRepository, Protocol):
    async def create(self, space: Space) -> Space: ...


class PersistenceRepositories(Protocol):
    tenant: TenantRepository
    user: UserRepository
    space: SpaceRepositoryWithCreate
    membership: SpaceMembershipRepository
    document: DocumentRepository
    job: IngestionJobRepository
    chunk: ChunkRepository
    retrieval_config: SpaceRetrievalConfigRepository
    object: StoredObjectRepository


def _now() -> datetime:
    return datetime.now(UTC)


def _chunk(
    document_id: UUID,
    sequence: int,
    *,
    version: int = 2,
    parent_id: str = "p1",
    chunk_order: int = 0,
    text: str | None = None,
) -> Chunk:
    return Chunk(
        document_id=document_id,
        document_version=version,
        sequence=sequence,
        text=text or f"chunk {sequence}",
        token_count=max(1, sequence + 1),
        text_for_embedding=f"embed {sequence}",
        parent_id=parent_id,
        parent_kind=ParentKind.SECTION,
        chunk_order=chunk_order,
        breadcrumb="Doc / Section",
        block_type=ContentBlockType.TEXT,
        metadata={"sequence": sequence},
    )


def _assert_same_object(stored: StoredObject, expected: StoredObject) -> None:
    """``stored_objects`` в D.1 не хранит ``created_at`` — сравниваем остальное."""

    assert stored.id == expected.id
    assert stored.object_key == expected.object_key
    assert stored.mime_type == expected.mime_type
    assert stored.size == expected.size
    assert stored.checksum == expected.checksum
    assert dict(stored.metadata) == dict(expected.metadata)


async def run_persistence_contract(repos: PersistenceRepositories) -> None:
    suffix = uuid4().hex[:12]

    # ----- tenants / users -------------------------------------------------
    tenant = Tenant(name=f"tenant-{suffix}", metadata={"tier": "test"})
    await repos.tenant.create(tenant)
    assert await repos.tenant.get(tenant.id) == tenant
    assert await repos.tenant.get(uuid4()) is None

    user = User(
        external_subject=f"subject-{suffix}",
        email=f"{suffix}@example.test",
        display_name="Contract User",
    )
    await repos.user.create(user)
    assert await repos.user.get(user.id) == user
    assert await repos.user.find_by_external_subject(user.external_subject) == user
    assert await repos.user.find_by_external_subject(f"missing-{suffix}") is None

    # ----- spaces / memberships -------------------------------------------
    space = await repos.space.create(Space(tenant_id=tenant.id, name="space-a"))
    other_space = await repos.space.create(Space(tenant_id=tenant.id, name="space-b"))
    assert await repos.space.get(space.id) == space

    membership = SpaceMembership(
        space_id=space.id,
        user_id=user.id,
        role=Role.USER,
        permissions={"search": True},
    )
    await repos.membership.upsert(membership)
    assert await repos.membership.get(space.id, user.id) == membership

    other_membership = SpaceMembership(
        space_id=other_space.id,
        user_id=user.id,
        role=Role.USER,
    )
    await repos.membership.upsert(other_membership)
    assert {item.id for item in await repos.space.list_for_user(user.id)} == {
        space.id,
        other_space.id,
    }
    assert {item.space_id for item in await repos.membership.list_for_space(space.id)} == {
        space.id
    }

    promoted = replace(membership, role=Role.SPACE_ADMIN, permissions={"admin": True})
    assert await repos.membership.upsert(promoted) == promoted
    assert await repos.membership.get(space.id, user.id) == promoted
    assert await repos.membership.get(other_space.id, uuid4()) is None

    # ----- documents: CRUD, soft delete, unique checksum ------------------
    checksum = f"checksum-{suffix}"
    document = Document(
        tenant_id=tenant.id,
        space_id=space.id,
        owner_id=user.id,
        filename="contract.pdf",
        mime_type="application/pdf",
        size=42,
        checksum=checksum,
        status=DocumentStatus.UPLOADED,
        metadata={"origin": "contract"},
    )
    assert await repos.document.create(document) == document
    assert await repos.document.get(document.id) == document
    assert await repos.document.find_by_checksum(space.id, checksum) == document

    second = Document(
        tenant_id=tenant.id,
        space_id=space.id,
        filename="second.pdf",
        size=1,
        checksum=f"other-{suffix}",
        status=DocumentStatus.UPLOADED,
    )
    await repos.document.create(second)
    page = await repos.document.list_by_space(
        tenant.id, space.id, limit=10, offset=0
    )
    assert {item.id for item in page} == {document.id, second.id}
    assert len(await repos.document.list_by_space(tenant.id, space.id, limit=1, offset=0)) == 1
    assert await repos.document.list_by_space(tenant.id, space.id, limit=10, offset=10) == []

    with pytest.raises(ConflictError):
        await repos.document.create(
            Document(
                tenant_id=tenant.id,
                space_id=space.id,
                filename="duplicate.pdf",
                size=1,
                checksum=checksum,
                status=DocumentStatus.UPLOADED,
            )
        )

    # Другой space — тот же checksum допустим.
    await repos.document.create(
        Document(
            tenant_id=tenant.id,
            space_id=other_space.id,
            filename="same-checksum.pdf",
            size=1,
            checksum=checksum,
            status=DocumentStatus.UPLOADED,
        )
    )

    ready = replace(document, status=DocumentStatus.READY, version=2)
    updated = await repos.document.update(ready)
    assert updated.status is DocumentStatus.READY
    assert updated.version == 2
    assert updated.updated_at >= document.updated_at
    stored_document = await repos.document.get(document.id)
    assert stored_document is not None
    assert stored_document.status is DocumentStatus.READY

    assert await repos.document.delete(document.id) is True
    assert await repos.document.get(document.id) is None
    assert await repos.document.find_by_checksum(space.id, checksum) is None
    assert await repos.document.delete(document.id) is False
    assert await repos.document.delete(uuid4()) is False
    with pytest.raises(NotFoundError):
        await repos.document.update(ready)

    # soft delete освобождает unique checksum
    replacement = await repos.document.create(
        Document(
            tenant_id=tenant.id,
            space_id=space.id,
            filename="replacement.pdf",
            size=2,
            checksum=checksum,
            status=DocumentStatus.UPLOADED,
        )
    )

    # ----- ingestion jobs: unique active + claim_next ---------------------
    queued = IngestionJob(
        document_id=replacement.id,
        document_version=10,
        status=IngestionJobStatus.QUEUED,
        priority=1,
    )
    await repos.job.create(queued)
    assert await repos.job.get(queued.id) == queued
    with pytest.raises(ConflictError):
        await repos.job.create(
            IngestionJob(
                document_id=replacement.id,
                document_version=10,
                status=IngestionJobStatus.QUEUED,
            )
        )

    completed = replace(
        queued,
        status=IngestionJobStatus.COMPLETED,
        finished_at=_now(),
    )
    await repos.job.update(completed)
    stored_job = await repos.job.get(queued.id)
    assert stored_job is not None
    assert stored_job.status is IngestionJobStatus.COMPLETED

    # После COMPLETED тот же (document_id, version) снова можно ставить.
    requeued = IngestionJob(
        document_id=replacement.id,
        document_version=10,
        status=IngestionJobStatus.QUEUED,
    )
    await repos.job.create(requeued)

    high = IngestionJob(
        document_id=replacement.id,
        document_version=11,
        status=IngestionJobStatus.QUEUED,
        priority=10,
    )
    await repos.job.create(high)

    claimed = await repos.job.claim_next("worker-1")
    assert claimed is not None
    assert claimed.id == high.id
    assert claimed.status is IngestionJobStatus.PROCESSING
    assert claimed.worker_id == "worker-1"
    assert claimed.attempts == 1
    assert claimed.started_at is not None

    low = await repos.job.claim_next("worker-2")
    assert low is not None
    assert low.id == requeued.id
    assert low.worker_id == "worker-2"

    assert await repos.job.claim_next("worker-3") is None

    failed = replace(claimed, status=IngestionJobStatus.FAILED, error="boom")
    await repos.job.update(failed)
    stored_high = await repos.job.get(high.id)
    assert stored_high is not None
    assert stored_high.status is IngestionJobStatus.FAILED
    with pytest.raises(NotFoundError):
        await repos.job.update(replace(queued, id=uuid4()))

    # ----- chunks: ordering, unique sequence, delete ----------------------
    chunks = (
        _chunk(replacement.id, 2, chunk_order=1, text="second"),
        _chunk(replacement.id, 1, chunk_order=0, text="first"),
        _chunk(replacement.id, 3, chunk_order=0, text="third"),
        _chunk(replacement.id, 4, parent_id="p2", chunk_order=0, text="other parent"),
    )
    assert await repos.chunk.create_many(chunks) == 4
    assert await repos.chunk.create_many(()) == 0

    by_version = await repos.chunk.list_by_document_version(replacement.id, 2)
    assert [chunk.sequence for chunk in by_version] == [1, 2, 3, 4]

    by_parent = await repos.chunk.list_by_parent(replacement.id, 2, "p1")
    assert [chunk.sequence for chunk in by_parent] == [1, 3, 2]
    assert await repos.chunk.list_by_parent(replacement.id, 2, "missing") == []

    with pytest.raises(ConflictError):
        await repos.chunk.create_many((_chunk(replacement.id, 1),))

    assert await repos.chunk.delete_by_document(replacement.id, version=1) == 0
    assert await repos.chunk.delete_by_document(replacement.id, version=2) == 4
    assert await repos.chunk.list_by_document_version(replacement.id, 2) == []

    extra = (_chunk(replacement.id, 1, version=3), _chunk(replacement.id, 2, version=3))
    await repos.chunk.create_many(extra)
    assert await repos.chunk.delete_by_document(replacement.id) == 2
    assert await repos.chunk.list_by_document_version(replacement.id, 3) == []

    # ----- stored objects: create/get/list_by_document/delete -------------
    original = StoredObject(
        object_key=f"objects/{suffix}/original.pdf",
        mime_type="application/pdf",
        size=42,
        checksum=f"sha-{suffix}",
        metadata={
            "document_id": str(replacement.id),
            "document_version": 1,
            "kind": "original",
        },
    )
    assert await repos.object.create(original) == original
    stored_original = await repos.object.get(original.id)
    assert stored_original is not None
    _assert_same_object(stored_original, original)
    assert await repos.object.get(uuid4()) is None

    attachment_v1 = StoredObject(
        object_key=f"objects/{suffix}/image-v1.png",
        mime_type="image/png",
        size=10,
        metadata={
            "document_id": str(replacement.id),
            "document_version": 1,
            "kind": "attachment",
        },
    )
    attachment_v2 = StoredObject(
        object_key=f"objects/{suffix}/image-v2.png",
        mime_type="image/png",
        size=11,
        metadata={
            "document_id": str(replacement.id),
            "document_version": 2,
            "kind": "attachment",
        },
    )
    foreign = StoredObject(
        object_key=f"objects/{suffix}/foreign.pdf",
        size=1,
        metadata={
            "document_id": str(second.id),
            "document_version": 1,
            "kind": "original",
        },
    )
    for item in (attachment_v1, attachment_v2, foreign):
        await repos.object.create(item)

    assert [item.id for item in await repos.object.list_by_document(replacement.id)] == sorted(
        (original.id, attachment_v1.id, attachment_v2.id), key=str
    )
    assert [
        item.id for item in await repos.object.list_by_document(replacement.id, 1)
    ] == sorted((original.id, attachment_v1.id), key=str)
    assert await repos.object.list_by_document(replacement.id, 99) == []
    # изоляция по document_id
    assert [
        item.id for item in await repos.object.list_by_document(second.id)
    ] == [foreign.id]
    assert await repos.object.list_by_document(uuid4()) == []

    with pytest.raises(ConflictError):
        await repos.object.create(
            StoredObject(
                object_key=original.object_key,
                size=1,
                metadata={"document_id": str(replacement.id), "document_version": 1},
            )
        )

    assert await repos.object.delete(original.id) is True
    assert await repos.object.get(original.id) is None
    assert await repos.object.delete(original.id) is False
    assert await repos.object.delete(uuid4()) is False
    assert [
        item.id for item in await repos.object.list_by_document(replacement.id)
    ] == sorted((attachment_v1.id, attachment_v2.id), key=str)

    # ----- space retrieval config -----------------------------------------
    config = SpaceRetrievalConfig(
        space_id=space.id,
        chunking_config={"chunk_size": 200, "overlap": 50},
        dense_model_id="dense-a",
        sparse_model_id="sparse-a",
        rerank_model_id="rerank-a",
        config_hash="a" * 64,
        collection_name=f"collection_{suffix}",
    )
    assert await repos.retrieval_config.upsert(config) == config
    assert await repos.retrieval_config.get(space.id) == config

    changed = replace(
        config,
        chunking_config={"chunk_size": 400, "overlap": 0},
        rerank_model_id=None,
        config_hash="b" * 64,
    )
    stored = await repos.retrieval_config.upsert(changed)
    assert stored.chunking_config == {"chunk_size": 400, "overlap": 0}
    assert stored.rerank_model_id is None
    assert stored.created_at == config.created_at
    stored_config = await repos.retrieval_config.get(space.id)
    assert stored_config is not None
    assert stored_config.config_hash == "b" * 64
    assert await repos.retrieval_config.get(other_space.id) is None
