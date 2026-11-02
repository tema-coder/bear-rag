"""Метрики харнесса оценки (слой 1 — целостность, REQ-3, AC-3).

Пакет содержит чистые функции без I/O: вход — иммутабельный снимок данных,
выход — иммутабельный dataclass. Ни файлов, ни сети, ни состояния процесса.

Публичный API реэкспортируется из :mod:`eval.metrics.integrity`::

    from eval.metrics import IntegrityInput, compute_integrity

Модуль импортируется без ``torch``/``transformers``/``qdrant_client``/
``numpy``: ``rag_parser.core.entities`` — stdlib-модуль, BPE поднимается
лениво внутри :mod:`eval.text.tokens` (TECH-4, REQ-17).
"""

from __future__ import annotations

from eval.metrics.integrity import (
    IntegrityInput,
    IntegrityMetrics,
    aggregate_integrity,
    atx_headers,
    compute_integrity,
    count_markdown_tables,
    percentile_nearest_rank,
)

__all__ = [
    "IntegrityInput",
    "IntegrityMetrics",
    "aggregate_integrity",
    "atx_headers",
    "compute_integrity",
    "count_markdown_tables",
    "percentile_nearest_rank",
]
