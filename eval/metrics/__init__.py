"""Метрики харнесса оценки: слои 1–3 (REQ-3, REQ-8, REQ-9).

Пакет содержит чистые функции без I/O: вход — иммутабельный снимок данных,
выход — иммутабельный dataclass. Ни файлов, ни сети, ни состояния процесса.

* :mod:`eval.metrics.integrity` — 8 метрик целостности (REQ-3, AC-3);
* :mod:`eval.metrics.models` — входные модели retrieval/parent;
* :mod:`eval.metrics.retrieval` — Recall/Precision/nDCG/MRR (REQ-8, AC-4);
* :mod:`eval.metrics.parent` — ParentRecall/AnswerContainment (REQ-9, AC-5).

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
from eval.metrics.models import (
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    GoldUnit,
    Hit,
    ordered_hits,
    top_k_hits,
    validate_k,
)
from eval.metrics.parent import (
    PARENT_KS,
    ParentMetrics,
    answer_containment_at_k,
    build_parent_text,
    evaluate_parent,
    parent_recall_at_k,
)
from eval.metrics.retrieval import (
    MRR_K,
    MRR_KS,
    NDCG_KS,
    RetrievalMetrics,
    evaluate_retrieval,
    is_relevant,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "MRR_K",
    "MRR_KS",
    "NDCG_KS",
    "PARENT_KS",
    "CorpusChunk",
    "CorpusIndex",
    "GoldQuestion",
    "GoldUnit",
    "Hit",
    "IntegrityInput",
    "IntegrityMetrics",
    "ParentMetrics",
    "RetrievalMetrics",
    "aggregate_integrity",
    "answer_containment_at_k",
    "atx_headers",
    "build_parent_text",
    "compute_integrity",
    "count_markdown_tables",
    "evaluate_parent",
    "evaluate_retrieval",
    "is_relevant",
    "mrr_at_k",
    "ndcg_at_k",
    "ordered_hits",
    "parent_recall_at_k",
    "percentile_nearest_rank",
    "precision_at_k",
    "recall_at_k",
    "top_k_hits",
    "validate_k",
]
