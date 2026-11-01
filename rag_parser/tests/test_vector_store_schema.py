"""Тесты stdlib-схемы коллекции (A.2/A.3) и «лёгкого» импорта пакета.

Схема описывается данными, а не ``qdrant_client.models``: в I3-T1 клиент
не установлен, а в I3-T2 те же константы превращаются в
``VectorParams``/``SparseVectorParams``/``PayloadSchemaType``.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rag_parser.core.errors import ConfigurationError
from rag_parser.infrastructure.vector_store import schema
from rag_parser.infrastructure.vector_store.schema import (
    DENSE_VECTOR_NAME,
    DISTANCE,
    INDEXED_PAYLOAD_KEYS,
    PAYLOAD_INDEXES,
    PAYLOAD_KEYS,
    PAYLOAD_SCHEMA_TYPES,
    REQUIRED_PAYLOAD_KEYS,
    SPARSE_VECTOR_NAME,
    CollectionSpec,
    collection_spec,
    missing_required_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAVY_MODULES = ("qdrant_client", "torch", "transformers", "numpy")


# --------------------------------------------------------------------------- #
# A.3: ключи payload
# --------------------------------------------------------------------------- #
def test_payload_keys_match_spec_a3() -> None:
    """Полный набор ключей payload точки (таблица A.3 ТЗ)."""
    assert PAYLOAD_KEYS == frozenset(
        {
            "chunk_id",
            "document_id",
            "document_version",
            "sequence",
            "session_id",
            "tenant_id",
            "space_id",
            "block_type",
            "parent_id",
            "breadcrumb",
            "chunk_order",
            "token_count",
            "mime_type",
            "filename",
            "text",
            "text_for_embedding",
        }
    )


def test_required_payload_keys_are_subset_and_minimal() -> None:
    """Обязательные ключи ⊆ полный набор и не содержат необязательных."""
    assert REQUIRED_PAYLOAD_KEYS <= PAYLOAD_KEYS
    assert REQUIRED_PAYLOAD_KEYS == frozenset(
        {"chunk_id", "document_id", "session_id", "sequence", "text"}
    )
    # Без ``text`` и ``session_id`` точка бессмысленна: поиск/удаление по
    # сессии и выдача текста — базовые операции контура.
    for key in ("chunk_id", "document_id", "session_id", "sequence", "text"):
        assert key in REQUIRED_PAYLOAD_KEYS


def test_missing_required_keys_helper() -> None:
    complete = {
        "chunk_id": "c",
        "document_id": "d",
        "session_id": "s",
        "sequence": 0,
        "text": "t",
    }

    assert missing_required_keys(complete) == frozenset()
    assert missing_required_keys({"session_id": "s"}) == REQUIRED_PAYLOAD_KEYS - {
        "session_id"
    }
    # Хелпер не мутирует вход.
    payload = {"session_id": "s"}
    missing_required_keys(payload)
    assert payload == {"session_id": "s"}


# --------------------------------------------------------------------------- #
# A.2: payload-индексы
# --------------------------------------------------------------------------- #
def test_payload_indexes_cover_expected_fields() -> None:
    """Индексируются идентификаторы, block_type и числовые поля (A.2)."""
    assert dict(PAYLOAD_INDEXES) == {
        "session_id": "keyword",
        "tenant_id": "keyword",
        "space_id": "keyword",
        "document_id": "keyword",
        "parent_id": "keyword",
        "block_type": "keyword",
        "sequence": "integer",
        "document_version": "integer",
    }
    assert INDEXED_PAYLOAD_KEYS == frozenset(PAYLOAD_INDEXES)


def test_payload_indexes_are_subset_of_payload_keys_with_known_types() -> None:
    assert INDEXED_PAYLOAD_KEYS <= PAYLOAD_KEYS
    assert set(PAYLOAD_INDEXES.values()) <= PAYLOAD_SCHEMA_TYPES
    assert PAYLOAD_SCHEMA_TYPES == {"keyword", "integer"}


def test_unindexed_spec_keys_are_not_indexed() -> None:
    """Ключи A.3 без индекса (text, breadcrumb, chunk_order, ...) не в индексах."""
    unindexed = PAYLOAD_KEYS - INDEXED_PAYLOAD_KEYS
    assert unindexed == frozenset(
        {
            "chunk_id",
            "breadcrumb",
            "chunk_order",
            "token_count",
            "mime_type",
            "filename",
            "text",
            "text_for_embedding",
        }
    )


def test_payload_indexes_are_immutable() -> None:
    """``MappingProxyType``: попытка записи — TypeError, а не тихая мутация."""
    with pytest.raises(TypeError):
        PAYLOAD_INDEXES["session_id"] = "integer"  # type: ignore[index]


# --------------------------------------------------------------------------- #
# A.4: спецификация коллекции
# --------------------------------------------------------------------------- #
def test_vector_names_and_distance() -> None:
    assert DENSE_VECTOR_NAME == "dense"
    assert SPARSE_VECTOR_NAME == "sparse"
    assert DISTANCE == "Cosine"


def test_collection_spec_fields() -> None:
    spec = collection_spec(1024)

    assert isinstance(spec, CollectionSpec)
    assert spec.dimension == 1024
    assert spec.distance == "Cosine"
    assert spec.dense_vector_name == "dense"
    assert spec.sparse_vector_name == "sparse"
    assert spec.sparse_idf is False


def test_collection_spec_uses_caller_sparse_idf() -> None:
    """``QDRANT_SPARSE_IDF`` передаёт вызывающий, схема ENV не читает."""
    assert collection_spec(8, sparse_idf=True).sparse_idf is True
    assert collection_spec(8, sparse_idf=False).sparse_idf is False


def test_collection_spec_is_frozen() -> None:
    spec = collection_spec(8)
    with pytest.raises(FrozenInstanceError):
        spec.dimension = 16  # type: ignore[misc]


@pytest.mark.parametrize("dimension", [0, -1])
def test_collection_spec_rejects_non_positive_dimension(dimension: int) -> None:
    with pytest.raises(ConfigurationError, match="dimension"):
        collection_spec(dimension)


def test_collection_spec_rejects_non_integer_dimension() -> None:
    with pytest.raises(ConfigurationError, match="dimension"):
        collection_spec("not-a-number")  # type: ignore[arg-type]


def test_collection_spec_accepts_positive_dimension_string() -> None:
    """ENV приходит строкой — ``int``-приведение допустимо."""
    assert collection_spec("16").dimension == 16  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# TECH-9 / AC-6: импорт без тяжёлых зависимостей
# --------------------------------------------------------------------------- #
def test_package_import_pulls_no_heavy_dependencies() -> None:
    """Импорт пакета в чистом процессе не тянет qdrant/torch/transformers/numpy."""
    checker = (
        "import sys\n"
        "import rag_parser.infrastructure.vector_store as vs\n"
        f"heavy = [m for m in {list(HEAVY_MODULES)!r} if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert vs.InMemoryVectorStore is not None\n"
        "assert callable(vs.fuse_rrf)\n"
        "assert vs.PAYLOAD_INDEXES['session_id'] == 'keyword'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", checker],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_schema_module_has_no_heavy_imports() -> None:
    """В исходнике ``schema.py`` нет импортов тяжёлых библиотек (TECH-9)."""
    source = Path(schema.__file__).read_text(encoding="utf-8")
    for module in HEAVY_MODULES:
        assert f"import {module}" not in source, module
        assert f"from {module}" not in source, module
