"""Percentile bootstrap CI для per-query метрик (REQ-21, research-08 §6.3).

Алгоритм зафиксирован, чтобы числа воспроизводились бит-в-бит:

* ``numpy.random.default_rng(seed)`` (PCG64), ``seed=42``;
* матрица индексов ``(n_boot, n)`` строится **один раз** на вызов; при
  одинаковом ``seed`` и одинаковом ``n`` она совпадает для всех метрик, то
  есть бутстрап получается paired (разности метрик сравнимы);
* перцентили 2.5/97.5 считаются ``numpy.percentile`` (метод ``linear``);
* запросы с нулевой метрикой не выбрасываются.

Модуль импортирует ``numpy`` лениво внутри функции: ``eval.metrics`` и
``eval`` остаются лёгкими при импорте (REQ-17, TECH-4).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

__all__ = ["BOOTSTRAP_N", "BOOTSTRAP_SEED", "bootstrap_ci"]

#: Число ресемплов и seed по умолчанию (REQ-21).
BOOTSTRAP_N: Final[int] = 1000
BOOTSTRAP_SEED: Final[int] = 42


def bootstrap_ci(
    values: Sequence[float],
    *,
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """``(mean, lo, hi)`` — percentile bootstrap CI среднего (paired).

    Args:
        values: per-query значения метрики (по одному на запрос).
        n: число bootstrap-ресемплов (по умолчанию 1000).
        seed: seed генератора ``default_rng`` (по умолчанию 42).
        alpha: уровень значимости; перцентили ``100*alpha/2`` и
            ``100*(1-alpha/2)`` (по умолчанию 2.5/97.5).

    Returns:
        ``(mean, lo, hi)``: среднее по исходной выборке и границы CI.
        Для пустого входа — ``(0.0, 0.0, 0.0)``.

    Raises:
        ValueError: ``n <= 0`` или ``alpha`` вне ``(0, 1)``.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive int; got {n!r}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha!r}")

    import numpy as np

    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n, array.size))
    means = array[indices].mean(axis=1)
    lo, hi = np.percentile(
        means, [100.0 * float(alpha) / 2.0, 100.0 * (1.0 - float(alpha) / 2.0)]
    )
    return (float(array.mean()), float(lo), float(hi))
