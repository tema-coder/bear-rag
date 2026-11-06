"""Переиспользуемый contract-набор для ``VectorIndex``.

Одинаковые сценарии прогоняются на ``InMemoryVectorIndex`` и
``QdrantVectorIndex`` в local mode (``QdrantClient(':memory:')``), без живого
сервера. Проверяются ACL, ветки dense/sparse, parent scroll, удаление и
валидация payload/векторов (REQ-B8, REQ-R1…R4/R10/R12/R13).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any
from uuid import UUID, uuid4

import pytest

from bear.domain.dto import RetrievalScope
from bear.domain.entities import Chunk, CollectionSpec, SparseVector, VectorPoint
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ConfigurationError, ValidationError
from bear.domain.ports import VectorIndex
from bear.domain.schema import PARENT_MAX_CHUNKS, build_payload

TENANT = "tenant-a"
SPACE = "space-a"
OTHER_TENANT = "tenant-b"
OTHER_SPACE = "space-other"
BULK_SPACE = "space-bulk"
CONFIG_HASH = "a" * 64
DIMENSION = 4
DENSE_MODEL = "dense-model"
SPARSE_MODEL = "sparse-model"


def make_spec(**overrides: object) -> CollectionSpec:
    values: dict[str, object] = {
        "name": "contract",
        "dense_dimension": DIMENSION,
        "sparse": True,
        "distance": "Cosine",
        "config_hash": CONFIG_HASH,
    }
    values.update(overrides)
    return CollectionSpec(**values)  # type: ignore[arg-type]


def make_chunk(
    document_id: UUID,
    sequence: int,
    text: str,
    *,
    version: int = 1,
    parent_id: str | None = "h_1",
    parent_kind: ParentKind = ParentKind.SECTION,
    chunk_order: int = 0,
    block_type: ContentBlockType = ContentBlockType.TEXT,
) -> Chunk:
    return Chunk(
        document_id=document_id,
        sequence=sequence,
        text=text,
        document_version=version,
        token_count=max(1, len(text.split())),
        text_for_embedding=f"enriched: {text}",
        parent_id=parent_id,
        parent_kind=parent_kind,
        chunk_order=chunk_order,
        block_type=block_type,
        breadcrumb="Chapter / Section",
    )


def make_point(
    chunk: Chunk,
    *,
    tenant_id: str = TENANT,
    space_id: str = SPACE,
    dense: tuple[float, ...] | None = None,
    sparse_indices: tuple[int, ...] = (1,),
    sparse_values: tuple[float, ...] = (1.0,),
) -> VectorPoint:
    payload = build_payload(
        chunk,
        tenant_id=tenant_id,
        space_id=space_id,
        filename="contract.pdf",
        config_hash=CONFIG_HASH,
        dense_model_id=DENSE_MODEL,
        sparse_model_id=SPARSE_MODEL,
        mime_type="application/pdf",
        created_at="2026-01-01T00:00:00+00:00",
    )
    return VectorPoint(
        id=chunk.id,
        dense=dense if dense is not None else (1.0, 0.0, 0.0, 0.0),
        sparse=SparseVector(sparse_indices, sparse_values),
        payload=payload,
    )


def _ids(hits: Sequence[Any]) -> list[str]:
    return [hit.chunk_id for hit in hits]


async def run_vector_index_contract(index: VectorIndex, spec: CollectionSpec) -> None:
    """Полный контракт; вызывается на каждом бэкенде отдельным тестом."""

    # Идемпотентность ensure_collection.
    await index.ensure_collection(spec)
    await index.ensure_collection(spec)

    document_id = uuid4()
    c1 = make_chunk(document_id, 0, "first text", chunk_order=0)
    c2 = make_chunk(
        document_id,
        1,
        "table text",
        chunk_order=1,
        block_type=ContentBlockType.TABLE,
    )
    c3 = make_chunk(
        document_id,
        2,
        "image text",
        chunk_order=2,
        block_type=ContentBlockType.IMAGE,
    )
    foreign_space = make_chunk(uuid4(), 0, "other space", chunk_order=0)
    foreign_tenant = make_chunk(uuid4(), 0, "other tenant", chunk_order=0)

    p1 = make_point(c1, dense=(1.0, 0.0, 0.0, 0.0), sparse_indices=(1,), sparse_values=(1.0,))
    p2 = make_point(c2, dense=(0.9, 0.1, 0.0, 0.0), sparse_indices=(2,), sparse_values=(1.0,))
    p3 = make_point(c3, dense=(0.0, 1.0, 0.0, 0.0), sparse_indices=(1,), sparse_values=(0.5,))
    p_other_space = make_point(
        foreign_space,
        space_id=OTHER_SPACE,
        dense=(1.0, 0.0, 0.0, 0.0),
    )
    p_other_tenant = make_point(
        foreign_tenant,
        tenant_id=OTHER_TENANT,
        dense=(1.0, 0.0, 0.0, 0.0),
    )

    assert await index.upsert([p1, p2, p3, p_other_space, p_other_tenant]) == 5

    scope = RetrievalScope(tenant_id=TENANT, space_id=SPACE)
    excluded = {str(foreign_space.id), str(foreign_tenant.id)}

    # Dense-ветка: ранги с 1, сырые конечные скоры, чужие tenant/space исключены.
    dense_hits = await index.search_dense((1.0, 0.0, 0.0, 0.0), scope, 10)
    assert [hit.rank for hit in dense_hits] == list(range(1, len(dense_hits) + 1))
    assert dense_hits[0].chunk_id == str(c1.id)
    assert not excluded & set(_ids(dense_hits))
    assert all(math.isfinite(hit.score) for hit in dense_hits)

    top_two = await index.search_dense((1.0, 0.0, 0.0, 0.0), scope, 2)
    assert [hit.rank for hit in top_two] == [1, 2]
    assert len(top_two) == 2

    # Sparse-ветка: отдельный запрос, ранги с 1, сырые скоры.
    sparse_hits = await index.search_sparse(
        SparseVector((1,), (1.0,)), scope, 10
    )
    sparse_by_id = {hit.chunk_id: hit for hit in sparse_hits}
    assert sparse_by_id[str(c1.id)].rank == 1
    assert sparse_by_id[str(c1.id)].score == pytest.approx(1.0, abs=1e-6)
    assert sparse_by_id[str(c3.id)].score == pytest.approx(0.5, abs=1e-6)
    assert [hit.rank for hit in sparse_hits] == list(range(1, len(sparse_hits) + 1))
    assert not excluded & set(_ids(sparse_hits))

    # block_types-фильтр (REQ-R13).
    table_scope = RetrievalScope(
        tenant_id=TENANT, space_id=SPACE, block_types=("table",)
    )
    table_hits = await index.search_dense((1.0, 0.0, 0.0, 0.0), table_scope, 10)
    assert _ids(table_hits) == [str(c2.id)]

    # Поиск в space/tenant без документов → 0 результатов.
    assert await index.search_dense(
        (1.0, 0.0, 0.0, 0.0),
        RetrievalScope(tenant_id=TENANT, space_id="space-absent"),
        10,
    ) == []
    assert await index.search_sparse(
        SparseVector((1,), (1.0,)),
        RetrievalScope(tenant_id="tenant-absent", space_id=SPACE),
        10,
    ) == []

    # Неполный ACL-скоуп → ConfigurationError до обращения к хранилищу.
    tampered = RetrievalScope(tenant_id=TENANT, space_id=SPACE)
    object.__setattr__(tampered, "space_id", "")
    with pytest.raises(ConfigurationError):
        await index.search_dense((1.0, 0.0, 0.0, 0.0), tampered, 10)

    # stats в ACL-скоупе: exact count.
    stats = await index.stats(scope)
    assert stats.collection
    assert stats.points == 3
    assert stats.dimension == DIMENSION
    assert stats.sparse is True
    assert stats.config_hash == CONFIG_HASH

    # scroll_by_parent: только чанки родителя, в chunk_order.
    parent_chunks = await index.scroll_by_parent(scope, document_id, 1, "h_1")
    assert [chunk.id for chunk in parent_chunks] == [c1.id, c2.id, c3.id]
    assert [chunk.chunk_order for chunk in parent_chunks] == [0, 1, 2]
    assert [chunk.text for chunk in parent_chunks] == [
        "first text",
        "table text",
        "image text",
    ]
    assert all(chunk.parent_kind is ParentKind.SECTION for chunk in parent_chunks)

    # Лимит 200 и сортировка при большем числе чанков.
    bulk_document_id = uuid4()
    bulk_scope = RetrievalScope(tenant_id=TENANT, space_id=BULK_SPACE)
    bulk_points = [
        make_point(
            make_chunk(
                bulk_document_id,
                order,
                f"bulk {order}",
                parent_id="h_bulk",
                chunk_order=order,
            ),
            space_id=BULK_SPACE,
            dense=(0.0, 0.0, 1.0, 0.0),
        )
        for order in range(PARENT_MAX_CHUNKS + 5)
    ]
    assert await index.upsert(bulk_points) == PARENT_MAX_CHUNKS + 5
    bulk_chunks = await index.scroll_by_parent(
        bulk_scope, bulk_document_id, 1, "h_bulk"
    )
    assert len(bulk_chunks) == PARENT_MAX_CHUNKS
    assert [chunk.chunk_order for chunk in bulk_chunks] == list(
        range(PARENT_MAX_CHUNKS)
    )

    # delete_by_document: exact count до удаления, повторное удаление → 0.
    assert (
        await index.delete_by_document(bulk_scope, bulk_document_id, 1)
        == PARENT_MAX_CHUNKS + 5
    )
    assert (await index.stats(bulk_scope)).points == 0
    assert await index.delete_by_document(bulk_scope, bulk_document_id, 1) == 0

    # Валидация до записи: nan/inf, id mismatch, обязательные ключи, размерность.
    with pytest.raises(ValidationError):
        await index.upsert([replace(p1, dense=(1.0, float("nan"), 0.0, 0.0))])
    with pytest.raises(ValidationError):
        await index.upsert(
            [replace(p1, sparse=SparseVector((1,), (float("inf"),)))]
        )
    with pytest.raises(ValidationError):
        await index.upsert([replace(p1, dense=(1.0, 0.0, 0.0))])
    mismatched_id_payload = dict(p1.payload)
    mismatched_id_payload["chunk_id"] = str(uuid4())
    with pytest.raises(ValidationError):
        await index.upsert([replace(p1, payload=mismatched_id_payload)])
    missing_payload = dict(p1.payload)
    missing_payload.pop("tenant_id")
    with pytest.raises(ValidationError):
        await index.upsert([replace(p1, payload=missing_payload)])

    # ensure_collection ловит несовпадение размерности/sparse.
    with pytest.raises(ConfigurationError):
        await index.ensure_collection(replace(spec, dense_dimension=DIMENSION + 1))
    with pytest.raises(ConfigurationError):
        await index.ensure_collection(replace(spec, sparse=False))
