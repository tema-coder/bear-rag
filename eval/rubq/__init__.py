"""RuBQ 2.0: детерминированная подвыборка для внешнего retrieval-baseline.

Пакет лёгкий: только stdlib + :mod:`eval.io` (REQ-17). Сеть, эмбеддеры и
Qdrant здесь не используются — сборка подвыборки полностью offline.

Состав:

* :mod:`eval.rubq.subset` — алгоритм research-08 §4 (фильтры F1–F5, выбор
  200 запросов, золотые, hard negatives, филлеры, канонический хеш);
* :mod:`eval.rubq.io` — запись ``passages/queries/qrels.jsonl`` и
  ``subset_meta.json``;
* :mod:`eval.rubq.load` — чтение и валидация артефактов.
"""

from __future__ import annotations

from eval.rubq.subset import (
    MIN_FILLER_CHARS,
    SEED,
    TARGET_PASSAGES,
    TARGET_QUERIES,
    RubqSubsetError,
    SubsetResult,
    build_subset,
    canonical_subset_sha256,
)

__all__ = [
    "MIN_FILLER_CHARS",
    "SEED",
    "TARGET_PASSAGES",
    "TARGET_QUERIES",
    "RubqSubsetError",
    "SubsetResult",
    "build_subset",
    "canonical_subset_sha256",
]

__version__ = "1.0.0"
