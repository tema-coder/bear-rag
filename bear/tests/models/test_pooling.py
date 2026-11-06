"""Pooling и нормализация dense-адаптера (REQ-M4)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from bear.infrastructure.models.dense_hf import (
    _l2_normalize,
    pool_hidden_state,
)


def test_last_token_pooling_right_padding() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [99.0, 99.0]],
            [[4.0, 0.0], [5.0, 0.0], [99.0, 99.0], [99.0, 99.0]],
        ]
    )
    attention = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    pooled = pool_hidden_state(hidden, attention, "last_token", torch)

    assert pooled.tolist() == [[3.0, 0.0], [5.0, 0.0]]


def test_last_token_pooling_left_padding() -> None:
    hidden = torch.tensor(
        [
            [[99.0, 99.0], [1.0, 0.0], [2.0, 0.0]],
            [[99.0, 99.0], [99.0, 99.0], [3.0, 0.0]],
        ]
    )
    attention = torch.tensor([[0, 1, 1], [0, 0, 1]])

    pooled = pool_hidden_state(hidden, attention, "last_token", torch)

    assert pooled.tolist() == [[2.0, 0.0], [3.0, 0.0]]


def test_mean_pooling_masks_padding() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]],
            [[5.0, 6.0], [100.0, 100.0], [100.0, 100.0]],
        ]
    )
    attention = torch.tensor([[1, 1, 0], [1, 0, 0]])

    pooled = pool_hidden_state(hidden, attention, "mean", torch)

    assert pooled.tolist() == [[2.0, 3.0], [5.0, 6.0]]


def test_cls_pooling() -> None:
    hidden = torch.tensor([[[1.0, 2.0], [9.0, 9.0]], [[3.0, 4.0], [8.0, 8.0]]])
    attention = torch.tensor([[1, 1], [1, 1]])

    pooled = pool_hidden_state(hidden, attention, "cls", torch)

    assert pooled.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_l2_normalize_gives_unit_norm() -> None:
    values = torch.tensor([[3.0, 4.0], [0.0, 2.0]])

    normalized = _l2_normalize(values, torch)

    norms = normalized.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
