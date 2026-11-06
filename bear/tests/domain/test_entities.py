"""Сущности домена: frozen, slots, независимость от входных контейнеров."""

from __future__ import annotations

import dataclasses
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from bear.domain import dto, entities
from bear.domain.entities import (
    Chunk,
    CollectionSpec,
    ContentBlock,
    ContentBlockType,
    Document,
    DocumentStatus,
    ModelDescriptor,
    ModelRole,
    ParentKind,
    ParsedDocument,
    SparseVector,
)
from bear.domain.errors import ValidationError

ENTITY_TYPES = [
    entities.Tenant,
    entities.User,
    entities.Space,
    entities.SpaceMembership,
    entities.Document,
    entities.StoredObject,
    entities.IngestionJob,
    entities.Chunk,
    entities.SpaceRetrievalConfig,
    entities.ParsedDocument,
    entities.ContentBlock,
    entities.VectorPoint,
    entities.SparseVector,
    entities.ModelDescriptor,
    entities.CollectionSpec,
]

DTO_TYPES = [
    dto.RetrievalScope,
    dto.BranchHit,
    dto.FusedHit,
    dto.RerankHit,
    dto.MatchedChild,
    dto.ParentResult,
    dto.SearchTrace,
    dto.SearchResponse,
    dto.UploadRequest,
    dto.UploadResult,
    dto.ProcessRequest,
    dto.ProcessResult,
    dto.IndexStats,
]


@pytest.mark.parametrize("cls", ENTITY_TYPES + DTO_TYPES)
def test_all_entities_and_dtos_are_frozen_with_slots(cls: type) -> None:
    assert dataclasses.is_dataclass(cls)
    assert cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert hasattr(cls, "__slots__")


def test_frozen_field_assignment_is_rejected() -> None:
    document = Document(
        tenant_id=uuid4(),
        space_id=uuid4(),
        filename="doc.pdf",
    )
    with pytest.raises(FrozenInstanceError):
        document.status = DocumentStatus.READY  # type: ignore[misc]


def test_metadata_is_copied_from_caller() -> None:
    metadata = {"k": "v"}
    document = Document(
        tenant_id=uuid4(),
        space_id=uuid4(),
        filename="doc.pdf",
        metadata=metadata,
    )
    metadata["k"] = "changed"
    assert document.metadata == {"k": "v"}


def test_replace_returns_new_object_and_keeps_original() -> None:
    original = Chunk(
        document_id=uuid4(),
        sequence=0,
        text="text",
        parent_kind=ParentKind.SECTION,
        parent_id="h_1",
    )
    changed = replace(original, text="new text")
    assert changed is not original
    assert original.text == "text"
    assert changed.text == "new text"
    assert changed.parent_kind is ParentKind.SECTION


def test_parsed_document_copies_block_and_attachment_lists() -> None:
    block = ContentBlock(
        type=ContentBlockType.TEXT,
        content="hello",
        position=0,
    )
    blocks = [block]
    attachments: list[object] = []
    parsed = ParsedDocument(
        document_id=uuid4(),
        text="hello",
        blocks=blocks,  # type: ignore[arg-type]
        attachments=attachments,  # type: ignore[arg-type]
    )
    blocks.append(block)
    attachments.append(object())
    assert parsed.blocks == (block,)
    assert parsed.attachments == ()


def test_sparse_vector_coerces_sequences_and_validates_length() -> None:
    indices = [1, 2]
    values = [0.5, 0.7]
    vector = SparseVector(indices=indices, values=values)  # type: ignore[arg-type]
    indices.append(3)
    assert vector.indices == (1, 2)
    assert vector.values == (0.5, 0.7)
    with pytest.raises(ValidationError):
        SparseVector(indices=(1,), values=(0.5, 0.6))
    with pytest.raises(ValidationError):
        SparseVector(indices=(-1,), values=(0.5,))


def test_model_descriptor_and_collection_spec_defaults() -> None:
    descriptor = ModelDescriptor(
        id="stub",
        role=ModelRole.DENSE,
        provider="stub",
        source="local_path",
        dimension=64,
        available=True,
    )
    assert descriptor.normalize is True
    assert descriptor.loaded is False
    spec = CollectionSpec(name="rag_stand_0123456789abcdef", dense_dimension=64)
    assert spec.sparse is True
    assert spec.distance == "Cosine"


def test_timezone_aware_defaults() -> None:
    document = Document(tenant_id=uuid4(), space_id=uuid4(), filename="doc.pdf")
    assert document.created_at.tzinfo is not None
    assert document.created_at.utcoffset() == datetime.now(UTC).utcoffset()
