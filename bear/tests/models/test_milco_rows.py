"""COO → SparseVector без весов (REQ-M5)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from bear.infrastructure.models.sparse_milco import _as_rows, _row_to_vector


def test_row_to_vector_sorts_and_drops_non_positive() -> None:
    indices = torch.tensor([[3, 1, 2]])
    values = torch.tensor([2.0, 5.0, -1.0])
    row = torch.sparse_coo_tensor(indices, values, size=(8,)).coalesce()

    vector = _row_to_vector(row)

    assert vector.indices == (1, 3)
    assert vector.values == (5.0, 2.0)


def test_as_rows_splits_batched_output() -> None:
    batch = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 2]]),
        torch.tensor([1.0, 2.0]),
        size=(2, 8),
    ).coalesce()

    rows = _as_rows(batch, 2)

    assert len(rows) == 2
