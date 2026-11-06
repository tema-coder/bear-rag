"""Схема payload Qdrant: константы, сборка и валидация (Приложение C)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from bear.domain.entities import Chunk, CollectionSpec, SparseVector, VectorPoint
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ConfigurationError, ValidationError
from bear.domain.schema import (
    PARENT_MAX_CHUNKS,
    PAYLOAD_INDEXES,
    PAYLOAD_KEYS,
    REQUIRED_PAYLOAD_KEYS,
    build_payload,
    chunk_from_payload,
    collection_name,
    missing_keys,
    validate_payload,
    validate_point,
    validate_sparse_vector,
    validate_vector,
)

TENANT = "tenant-a"
SPACE = "space-a"
CONFIG_HASH = "a" * 64


def _chunk(**overrides: object) -> Chunk:
    document_id = uuid4()
    values: dict[str, object] = {
        "document_id": document_id,
        "sequence": 3,
        "text": "raw text",
        "document_version": 2,
        "token_count": 12,
        "text_for_embedding": "enriched text",
        "parent_id": "h_1",
        "parent_kind": ParentKind.SECTION,
        "chunk_order": 1,
        "breadcrumb": "Chapter / Section",
        "block_type": ContentBlockType.TABLE,
    }
    values.update(overrides)
    return Chunk(**values)  # type: ignore[arg-type]


def _payload(chunk: Chunk | None = None) -> dict[str, object]:
    return build_payload(
        chunk or _chunk(),
        tenant_id=TENANT,
        space_id=SPACE,
        filename="doc.pdf",
        config_hash=CONFIG_HASH,
        dense_model_id="dense-model",
        sparse_model_id="sparse-model",
        mime_type="application/pdf",
        table_representation="| a | b |",
        created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
    )


def _spec(**overrides: object) -> CollectionSpec:
    values: dict[str, object] = {
        "name": "contract",
        "dense_dimension": 4,
        "sparse": True,
        "distance": "Cosine",
        "config_hash": CONFIG_HASH,
    }
    values.update(overrides)
    return CollectionSpec(**values)  # type: ignore[arg-type]


def test_payload_constants_match_appendix_c() -> None:
    assert len(PAYLOAD_KEYS) == len(set(PAYLOAD_KEYS))
    assert set(REQUIRED_PAYLOAD_KEYS) <= set(PAYLOAD_KEYS)
    assert "parent_id" not in REQUIRED_PAYLOAD_KEYS
    assert "text_for_embedding" not in REQUIRED_PAYLOAD_KEYS
    assert PAYLOAD_INDEXES["tenant_id"] == "keyword"
    assert PAYLOAD_INDEXES["chunk_order"] == "integer"
    assert PARENT_MAX_CHUNKS == 200


def test_build_payload_has_all_keys_and_does_not_mutate_chunk() -> None:
    chunk = _chunk()
    metadata_before = dict(chunk.metadata)
    payload = _payload(chunk)

    assert set(payload) == set(PAYLOAD_KEYS)
    assert missing_keys(payload) == ()
    assert payload["chunk_id"] == str(chunk.id)
    assert payload["document_id"] == str(chunk.document_id)
    assert payload["parent_kind"] == "section"
    assert payload["block_type"] == "table"
    assert str(payload["created_at"]).startswith("2026-01-02T03:04:05")
    assert chunk.metadata == metadata_before


def test_build_payload_defaults_created_at_to_utc_iso() -> None:
    payload = build_payload(
        _chunk(parent_id=None, parent_kind=ParentKind.NONE),
        tenant_id=TENANT,
        space_id=SPACE,
        filename="doc.pdf",
        config_hash=CONFIG_HASH,
        dense_model_id="dense-model",
        sparse_model_id="sparse-model",
    )
    assert payload["parent_id"] is None
    assert payload["parent_kind"] == "none"
    assert payload["created_at"].endswith("+00:00")


def test_missing_keys_reports_absent_and_none() -> None:
    payload = _payload()
    payload.pop("document_id")
    payload["text"] = None
    assert set(missing_keys(payload)) == {"document_id", "text"}


def test_validate_payload_rejects_missing_nan_and_bad_enums() -> None:
    validate_payload(_payload())

    missing = _payload()
    missing.pop("tenant_id")
    with pytest.raises(ValidationError):
        validate_payload(missing)

    non_finite = _payload()
    non_finite["token_count"] = float("nan")
    with pytest.raises(ValidationError):
        validate_payload(non_finite)

    bad_parent = _payload()
    bad_parent["parent_kind"] = "chapter"
    with pytest.raises(ValidationError):
        validate_payload(bad_parent)

    bad_block = _payload()
    bad_block["block_type"] = "video"
    with pytest.raises(ValidationError):
        validate_payload(bad_block)


def test_validate_vector_checks_dimension_and_finiteness() -> None:
    assert validate_vector([1.0, 2.0], dimension=2) == (1.0, 2.0)
    with pytest.raises(ValidationError):
        validate_vector([1.0], dimension=2)
    with pytest.raises(ValidationError):
        validate_vector([1.0, float("inf")])
    with pytest.raises(ValidationError):
        validate_vector([1.0, float("nan")], name="dense")


def test_validate_sparse_vector_invariants() -> None:
    assert validate_sparse_vector([1, 3], [0.5, 0.7]) == ((1, 3), (0.5, 0.7))
    with pytest.raises(ValidationError):
        validate_sparse_vector([1], [0.5, 0.7])
    with pytest.raises(ValidationError):
        validate_sparse_vector([-1], [0.5])
    with pytest.raises(ValidationError):
        validate_sparse_vector([1], [float("inf")])


def test_validate_point_requires_id_match_dimension_and_payload() -> None:
    chunk = _chunk()
    payload = build_payload(
        chunk,
        tenant_id=TENANT,
        space_id=SPACE,
        filename="doc.pdf",
        config_hash=CONFIG_HASH,
        dense_model_id="dense-model",
        sparse_model_id="sparse-model",
    )
    point = VectorPoint(
        id=chunk.id,
        dense=(1.0, 0.0, 0.0, 0.0),
        sparse=SparseVector((1,), (1.0,)),
        payload=payload,
    )
    validate_point(point, _spec())

    with pytest.raises(ValidationError):
        validate_point(replace(point, dense=(1.0, 0.0, 0.0)), _spec())

    wrong_id = uuid4()
    with pytest.raises(ValidationError):
        validate_point(replace(point, id=wrong_id), _spec())

    broken = dict(payload)
    broken.pop("config_hash")
    with pytest.raises(ValidationError):
        validate_point(replace(point, payload=broken), _spec())


def test_chunk_from_payload_roundtrip() -> None:
    chunk = _chunk()
    payload = build_payload(
        chunk,
        tenant_id=TENANT,
        space_id=SPACE,
        filename="doc.pdf",
        config_hash=CONFIG_HASH,
        dense_model_id="dense-model",
        sparse_model_id="sparse-model",
    )
    restored = chunk_from_payload(str(chunk.id), payload)
    assert restored == chunk


def test_collection_name_uses_hash16() -> None:
    assert collection_name(CONFIG_HASH) == "rag_stand_" + "a" * 16
    assert collection_name(CONFIG_HASH, prefix="rag") == "rag_" + "a" * 16
    with pytest.raises(ConfigurationError):
        collection_name("short")
    with pytest.raises(ConfigurationError):
        collection_name(CONFIG_HASH, prefix="")
