"""Тесты ``fuse_rrf`` (A.5 ТЗ, ADR-002): формула, объединение, детерминизм.

``fuse_rrf`` — единственная реализация RRF в коде, поэтому здесь же
проверяется, что константа по умолчанию совпадает с ENV-настройкой ``RRF_K``.
"""

from __future__ import annotations

import inspect

import pytest

from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.infrastructure.vector_store import DEFAULT_RRF_K, fuse_rrf
from rag_parser.infrastructure.vector_store.rrf import fuse_rrf as fuse_rrf_module


def test_default_rrf_k_matches_settings_default() -> None:
    """Литерал 60 в ``rrf.py`` не расходится с ``Settings.RRF_K``."""
    default = inspect.signature(fuse_rrf).parameters["rrf_k"].default
    assert default == DEFAULT_RRF_K == 60
    assert Settings.model_fields["RRF_K"].default == DEFAULT_RRF_K


def test_single_branch_formula() -> None:
    """``score = 1/(k+rank)``, ранг с 1, порядок ветки сохраняется."""
    fused = fuse_rrf(
        [("b", 0.9), ("a", 0.5)],
        [],
        top_k=10,
        rrf_k=60,
    )

    assert fused == [
        ("b", pytest.approx(1.0 / 61), pytest.approx(0.9), 0.0),
        ("a", pytest.approx(1.0 / 62), pytest.approx(0.5), 0.0),
    ]


def test_two_branch_union_sums_contributions() -> None:
    """Хит в обеих ветках получает сумму вкладов; в одной — только свой."""
    fused = fuse_rrf(
        [("shared", 0.7), ("dense-only", 0.3)],
        [("shared", 0.2), ("sparse-only", 0.1)],
        top_k=10,
        rrf_k=60,
    )
    scores = {chunk_id: rrf for chunk_id, rrf, *_ in fused}

    assert scores["shared"] == pytest.approx(1.0 / 61 + 1.0 / 61)
    assert scores["dense-only"] == pytest.approx(1.0 / 62)
    assert scores["sparse-only"] == pytest.approx(1.0 / 62)
    assert [chunk_id for chunk_id, *_ in fused][0] == "shared"


def test_branch_scores_are_reported_separately() -> None:
    """Результат несёт все три скора; отсутствующая ветка — ``0.0``."""
    (chunk_id, rrf_score, dense_score, sparse_score) = fuse_rrf(
        [("c", 0.4)],
        [("c", 2.5)],
        top_k=1,
    )[0]

    assert chunk_id == "c"
    assert rrf_score == pytest.approx(2.0 / 61)
    assert dense_score == pytest.approx(0.4)
    assert sparse_score == pytest.approx(2.5)


def test_tie_break_by_chunk_id_is_deterministic() -> None:
    """Равные ``rrf_score`` упорядочены по возрастанию ``chunk_id``."""
    dense = [("z", 1.0), ("a", 0.9)]
    sparse = [("a", 0.2), ("z", 0.1)]

    first = fuse_rrf(dense, sparse, top_k=10)
    second = fuse_rrf(dense, sparse, top_k=10)

    assert [chunk_id for chunk_id, *_ in first] == ["a", "z"]
    assert first == second
    # Обе точки поменялись рангами между ветками — вклады равны.
    assert first[0][1] == first[1][1]
    assert first[0][1] == pytest.approx(1.0 / 61 + 1.0 / 62)


def test_top_k_truncates_sorted_result() -> None:
    """``top_k`` режет уже отсортированный список."""
    fused = fuse_rrf([("a", 1.0), ("b", 0.9), ("c", 0.8)], [], top_k=2)

    assert [chunk_id for chunk_id, *_ in fused] == ["a", "b"]


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_non_positive_yields_empty(top_k: int) -> None:
    assert fuse_rrf([("a", 1.0)], [("b", 1.0)], top_k=top_k) == []


@pytest.mark.parametrize("rrf_k", [0, -5])
def test_rrf_k_must_be_positive(rrf_k: int) -> None:
    with pytest.raises(ConfigurationError, match="rrf_k"):
        fuse_rrf([("a", 1.0)], [], top_k=5, rrf_k=rrf_k)


def test_empty_branches_yield_empty_result() -> None:
    assert fuse_rrf([], [], top_k=10) == []


def test_duplicate_id_keeps_best_rank() -> None:
    """Повтор id в ветке не добавляет второй вклад; ранг — позиция в ветке."""
    fused = fuse_rrf([("a", 0.9), ("a", 0.1), ("b", 0.5)], [], top_k=10)
    scores = {chunk_id: rrf for chunk_id, rrf, *_ in fused}

    assert len(fused) == 2
    assert scores["a"] == pytest.approx(1.0 / 61)
    # ``b`` стоит третьим элементом последовательности — ранг 3.
    assert scores["b"] == pytest.approx(1.0 / 63)


def test_inputs_are_not_mutated() -> None:
    """Входные последовательности и кортежи не меняются."""
    dense = (("a", 1.0), ("b", 0.5))
    sparse = [("b", 2.0)]

    fuse_rrf(dense, sparse, top_k=10)

    assert dense == (("a", 1.0), ("b", 0.5))
    assert sparse == [("b", 2.0)]


def test_package_reexports_the_only_implementation() -> None:
    """Пакетный ``fuse_rrf`` — тот же объект из ``rrf.py`` (одна реализация)."""
    assert fuse_rrf is fuse_rrf_module
