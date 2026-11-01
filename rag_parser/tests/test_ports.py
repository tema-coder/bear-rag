"""Тесты портов векторного контура (``rag_parser/core/ports.py``).

Проверяют контракт Приложения A.1 ТЗ ``embedding-qdrant-mvp``:
* модуль импортируется без тяжёлых зависимостей (subprocess-проверка);
* ``RetrievalFilters`` не создаётся без ``session_id`` (RISK-6);
* DTO неизменяемы;
* ``EmbeddingProvider.embed_query`` по умолчанию делегирует в ``embed``;
* ``SparseEncoder.encode_query`` по умолчанию делегирует в ``encode``,
  а наследник может переопределить его (асимметричный query-путь, L-01);
* все ABC не инстанцируются.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from dataclasses import MISSING, FrozenInstanceError, fields
from pathlib import Path
from typing import Sequence
from uuid import UUID, uuid4

import pytest

from rag_parser.core import ports
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import (
    EmbeddingProvider,
    IndexStats,
    ModelInfo,
    Reranker,
    RetrievalFilters,
    SearchHit,
    SparseEncoder,
    SparseVector,
    VectorPoint,
    VectorStore,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAVY_MODULES = ("torch", "transformers", "qdrant_client", "numpy")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _DenseProvider(EmbeddingProvider):
    """Минимальный провайдер: ``embed_query`` не переопределён."""

    @property
    def dimension(self) -> int:
        return 3

    def embed(self, text: str) -> list[float]:
        return [float(len(text)), 0.5, 1.0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="test",
            model_name="dummy",
            revision=None,
            dimension=3,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )


def _sparse() -> SparseVector:
    return SparseVector(indices=(1, 2), values=(0.5, 0.25))


class _SparseEncoderMock(SparseEncoder):
    """Минимальный кодировщик: ``encode_query`` не переопределён (L-01)."""

    def encode(self, text: str) -> SparseVector:
        return SparseVector(indices=(len(text),), values=(1.0,))

    def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self.encode(text) for text in texts]

    def info(self) -> ModelInfo:
        return _model_info()


class _AsymmetricSparseEncoder(_SparseEncoderMock):
    """Наследник с асимметричным query-путём (как ``NeuralSparseEncoder``)."""

    def encode_query(self, text: str) -> SparseVector:
        return SparseVector(indices=(99,), values=(2.0,))


def _model_info() -> ModelInfo:
    return ModelInfo(
        role="sparse",
        provider="test",
        model_name="dummy",
        revision="main",
        dimension=None,
        device="cpu",
        dtype="float32",
        max_tokens=8192,
        loaded=False,
    )


def _vector_point() -> VectorPoint:
    return VectorPoint(
        id=uuid4(),
        dense=(0.1, 0.2),
        sparse=_sparse(),
        payload={"session_id": "s-1"},
    )


# --------------------------------------------------------------------------- #
# Импорт без тяжёлых зависимостей
# --------------------------------------------------------------------------- #


def test_ports_import_is_dependency_free() -> None:
    """Импорт модуля в чистом процессе не тянет torch/transformers/qdrant/numpy."""
    checker = (
        "import sys\n"
        "import rag_parser.core.ports as p\n"
        f"heavy = [m for m in {list(HEAVY_MODULES)!r} if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert p.EmbeddingProvider is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", checker],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for module in HEAVY_MODULES:
        assert module not in result.stderr


def test_public_names_exported() -> None:
    """``__all__`` содержит все публичные контракты и не более."""
    assert set(ports.__all__) == {
        "SparseVector",
        "ModelInfo",
        "RetrievalFilters",
        "VectorPoint",
        "SearchHit",
        "IndexStats",
        "EmbeddingProvider",
        "SparseEncoder",
        "Reranker",
        "VectorStore",
    }
    for name in ports.__all__:
        assert hasattr(ports, name), name


# --------------------------------------------------------------------------- #
# RetrievalFilters: session_id обязателен
# --------------------------------------------------------------------------- #


def test_filters_require_session_id() -> None:
    """``RetrievalFilters()`` без session_id — TypeError (RISK-6)."""
    with pytest.raises(TypeError):
        RetrievalFilters()  # type: ignore[call-arg]


def test_filters_session_id_has_no_default() -> None:
    """У поля ``session_id`` нет значения по умолчанию."""
    session_id_field = next(f for f in fields(RetrievalFilters) if f.name == "session_id")
    assert session_id_field.default is MISSING
    assert session_id_field.default_factory is MISSING


def test_filters_defaults_are_immutable_friendly() -> None:
    """Остальные поля по умолчанию пустые/None, block_types — пустой tuple."""
    filters = RetrievalFilters(session_id="s-1")
    assert filters.tenant_id is None
    assert filters.space_id is None
    assert filters.document_id is None
    assert filters.document_version is None
    assert filters.block_types == ()


# --------------------------------------------------------------------------- #
# RetrievalFilters.scoped: обязательный скоуп (M-01)
# --------------------------------------------------------------------------- #


def test_scoped_constructor_sets_full_scope() -> None:
    """``scoped`` заполняет обязательные поля и оставляет опции пустыми."""
    filters = RetrievalFilters.scoped("s-1", "t-1", "sp-1")

    assert (filters.session_id, filters.tenant_id, filters.space_id) == (
        "s-1",
        "t-1",
        "sp-1",
    )
    assert filters.document_id is None
    assert filters.document_version is None
    assert filters.block_types == ()


def test_scoped_constructor_passes_optional_fields() -> None:
    """Опциональные фильтры передаются, ``block_types`` приводится к tuple."""
    filters = RetrievalFilters.scoped(
        "s-1",
        "t-1",
        "sp-1",
        document_id="doc-1",
        document_version=3,
        block_types=["text", "table"],  # type: ignore[arg-type]
    )

    assert filters.document_id == "doc-1"
    assert filters.document_version == 3
    assert filters.block_types == ("text", "table")
    assert isinstance(filters.block_types, tuple)


@pytest.mark.parametrize(
    ("args", "field"),
    [
        pytest.param(("", "t-1", "sp-1"), "session_id", id="empty-session"),
        pytest.param(("   ", "t-1", "sp-1"), "session_id", id="blank-session"),
        pytest.param(("s-1", "", "sp-1"), "tenant_id", id="empty-tenant"),
        pytest.param(("s-1", "t-1", "\t\n"), "space_id", id="blank-space"),
        pytest.param(("s-1", None, "sp-1"), "tenant_id", id="none-tenant"),
        pytest.param(("s-1", "t-1", None), "space_id", id="none-space"),
    ],
)
def test_scoped_constructor_rejects_incomplete_scope(args, field: str) -> None:
    """Пустой/нестроковый скоуп → ``ConfigurationError`` с именем поля."""
    with pytest.raises(ConfigurationError, match=field):
        RetrievalFilters.scoped(*args)  # type: ignore[arg-type]


def test_scoped_constructor_returns_frozen_filters() -> None:
    """``scoped`` возвращает иммутабельный DTO, как и обычный конструктор."""
    filters = RetrievalFilters.scoped("s-1", "t-1", "sp-1")

    with pytest.raises(FrozenInstanceError):
        filters.tenant_id = "t-2"  # type: ignore[misc]


def test_scoped_constructor_is_a_classmethod() -> None:
    """``scoped`` — classmethod (позволяет подклассам/тестам не дублировать логику)."""
    assert isinstance(inspect.getattr_static(RetrievalFilters, "scoped"), classmethod)


# --------------------------------------------------------------------------- #
# DTO frozen
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("obj_factory", "attr", "value"),
    [
        (_sparse, "indices", (3,)),
        (_model_info, "provider", "other"),
        (_vector_point, "dense", (9.0,)),
    ],
)
def test_dto_frozen(obj_factory, attr: str, value: object) -> None:
    """Присваивание в frozen DTO — FrozenInstanceError."""
    obj = obj_factory()
    with pytest.raises(FrozenInstanceError):
        setattr(obj, attr, value)


def test_all_dtos_are_frozen() -> None:
    """Все шесть DTO помечены frozen=True."""
    for cls in (SparseVector, ModelInfo, RetrievalFilters, VectorPoint, SearchHit, IndexStats):
        assert cls.__dataclass_params__.frozen, cls.__name__


def test_search_hit_optional_scores_default_none() -> None:
    """Опциональные скоры ``SearchHit`` по умолчанию None."""
    hit = SearchHit(chunk_id="c-1", score=0.9, payload={})
    assert hit.dense_score is None
    assert hit.sparse_score is None
    assert hit.rrf_score is None
    assert hit.rerank_score is None


# --------------------------------------------------------------------------- #
# EmbeddingProvider.embed_query
# --------------------------------------------------------------------------- #


def test_embed_query_default_delegates() -> None:
    """Без переопределения ``embed_query`` возвращает результат ``embed``."""
    provider = _DenseProvider()
    assert provider.embed_query("текст") == provider.embed("текст") == [5.0, 0.5, 1.0]


def test_embed_query_is_concrete_on_abc() -> None:
    """``embed_query`` — конкретный метод ABC, а не abstractmethod."""
    assert not getattr(EmbeddingProvider.embed_query, "__isabstractmethod__", False)


# --------------------------------------------------------------------------- #
# SparseEncoder.encode_query (REQ-12, L-01)
# --------------------------------------------------------------------------- #


def test_sparse_encode_query_default_delegates() -> None:
    """Наследник только с ``encode``/``encode_batch``/``info`` инстанцируется."""
    encoder = _SparseEncoderMock()
    assert encoder.encode_query("абв") == encoder.encode("абв")


def test_sparse_encode_query_is_concrete_on_abc() -> None:
    """``encode_query`` — конкретный метод порта, а не abstractmethod."""
    assert not getattr(SparseEncoder.encode_query, "__isabstractmethod__", False)


def test_sparse_abstract_methods_unchanged() -> None:
    """Дефолт ``encode_query`` не добавил новых абстрактных методов."""
    assert SparseEncoder.__abstractmethods__ == frozenset(
        {"encode", "encode_batch", "info"}
    )


def test_sparse_encode_query_override_is_dispatched() -> None:
    """Полиморфизм: переопределение вызывается через тип порта."""
    encoder: SparseEncoder = _AsymmetricSparseEncoder()
    query = encoder.encode_query("абв")

    assert query == SparseVector(indices=(99,), values=(2.0,))
    assert query != encoder.encode("абв")


def test_sparse_encode_query_signature_matches_port() -> None:
    """Сигнатура и аннотация возврата у переопределения совпадают с портом."""
    port_params = list(inspect.signature(SparseEncoder.encode_query).parameters)
    assert port_params == ["self", "text"]
    assert (
        inspect.signature(SparseEncoder.encode_query).return_annotation
        == inspect.signature(_AsymmetricSparseEncoder.encode_query).return_annotation
        == "SparseVector"
    )


# --------------------------------------------------------------------------- #
# ABC не инстанцируются
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("abc_cls", [EmbeddingProvider, SparseEncoder, Reranker, VectorStore])
def test_abcs_not_instantiable(abc_cls) -> None:
    """Все четыре порта — ABC, инстанцирование запрещено."""
    with pytest.raises(TypeError):
        abc_cls()  # type: ignore[abstract]


def test_vector_store_methods_require_filters() -> None:
    """Сигнатуры VectorStore принимают RetrievalFilters (контракт A.1)."""
    for method_name in ("delete", "search", "search_hybrid", "stats"):
        method = getattr(VectorStore, method_name)
        annotations = getattr(method, "__annotations__", {})
        assert "filters" in annotations, method_name


def test_vector_point_dense_is_tuple_of_float() -> None:
    """``VectorPoint.dense`` в контракте — tuple[float, ...]."""
    point = _vector_point()
    assert isinstance(point.id, UUID)
    assert isinstance(point.dense, tuple)
    assert isinstance(point.sparse, SparseVector)
    assert isinstance(point.payload, dict)
