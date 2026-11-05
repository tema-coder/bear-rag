"""RuBQ 2.0 sparse-only выдача победителя MILCO (E7-T4).

Прод-путь ``SearchService.search`` всегда гибридный (RRF), поэтому «чисто
MILCO» числа RuBQ снимаются прямыми ``query_points`` по named-вектору
``sparse`` — как в :mod:`eval.harness.sparse_only`, но на RuBQ-подвыборке.
Метрики считает :func:`eval.rubq.run.compute_rubq_metrics` (те же формулы,
что у hybrid): R@10/50, nDCG@10, MRR@10 + bootstrap CI95.

Прогон только читает коллекцию (``not_prod_path: true``), ничего не пишет в
Qdrant; артефакты — ``eval/results/<run_id>/``. Тексты не логируются.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from eval.config import make_run_id
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError
from eval.harness.hnsw_ablation import build_query_filter
from eval.io.jsonl import write_json, write_jsonl
from eval.rubq.load import RubqSubset
from eval.rubq.run import (
    QUERY_STAGE,
    RUBQ_DATASET,
    RUBQ_TOP_K,
    _percentile,
    _rank_hits,
    _write_metrics_csv,
    compute_rubq_metrics,
)
from eval.runtime import MEMORY_LIMIT_MB, memory_guard, peak_rss_mb, versions
from eval.store.collection import read_collection_actuals
from eval.store.isolation import collection_counts
from rag_parser.core.ports import RetrievalFilters

__all__ = [
    "NOT_PROD_PATH",
    "SPARSE_ONLY_STAGE",
    "RubqSparseRun",
    "run_rubq_sparse_only",
]

#: Явная пометка «не прод-путь» (TECH-8).
NOT_PROD_PATH: Final[bool] = True
SPARSE_ONLY_STAGE: Final[str] = "rubq_sparse_only"
_SPARSE_VECTOR_NAME: Final[str] = "sparse"
_MESSAGE_LIMIT: Final[int] = 2048


@dataclass(frozen=True, slots=True)
class RubqSparseRun:
    """Итог sparse-only прогона: ``run_id``, каталог и payload ``run.json``."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]


def _zero_timings() -> dict[str, float]:
    return {
        "embedding_ms": 0.0,
        "sparse_ms": 0.0,
        "search_ms": 0.0,
        "rerank_ms": 0.0,
        "total_ms": 0.0,
    }


def _isolation_payload(
    before: Mapping[str, int], after: Mapping[str, int], collection: str
) -> dict[str, Any]:
    others_before = {
        name: count for name, count in before.items() if name != collection
    }
    others_after = {name: count for name, count in after.items() if name != collection}
    return {
        "collections_before": dict(before),
        "collections_after": dict(after),
        "other_collections_unchanged": others_before == others_after,
    }


def run_rubq_sparse_only(
    subset: RubqSubset,
    *,
    stack: Any,
    client: Any,
    collection: str,
    filters: RetrievalFilters,
    results_dir: Path,
    run_id: str | None = None,
    top_k: int = RUBQ_TOP_K,
    now: datetime | None = None,
    memory_limit_mb: float = MEMORY_LIMIT_MB,
) -> RubqSparseRun:
    """200 запросов RuBQ прямыми ``query_points`` по ``sparse`` (read-only).

    Raises:
        EvalConfigError: не RuBQ-скоуп, не eval-коллекция или ``top_k``.
        VectorStoreUnavailableError: Qdrant недоступен/коллекции нет.
    """
    from qdrant_client import models

    if not isinstance(filters, RetrievalFilters):
        raise EvalConfigError("filters must be RetrievalFilters")
    if not collection.startswith("rag_eval_"):
        raise EvalConfigError(
            f"sparse-only reads only rag_eval_* collections; got {collection!r}"
        )
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise EvalConfigError(f"top_k must be a positive int; got {top_k!r}")

    started = time.perf_counter()
    actual = read_collection_actuals(client, collection, prefetch=top_k)
    digest = str(actual.config_hash or "")
    effective_run_id = run_id or make_run_id(
        now or datetime.now(timezone.utc), digest or "0" * 64
    )
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_before = collection_counts(client)
    query_filter = build_query_filter(filters)

    queries = sorted(subset.queries, key=lambda row: int(str(row.get("query_id"))))
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    hits_by_query: dict[str, tuple[tuple[str, float], ...]] = {}
    totals: list[float] = []

    for number, query in enumerate(queries, start=1):
        if number % 25 == 0:
            memory_guard("run/query", limit_mb=memory_limit_mb)
        query_id = str(query.get("query_id"))
        timings = _zero_timings()
        try:
            sparse_started = time.perf_counter()
            vector = stack.sparse.encode_query(str(query.get("question_text", "")))
            timings["sparse_ms"] = (time.perf_counter() - sparse_started) * 1000.0
            points: Sequence[Any] = ()
            if vector.indices:
                search_started = time.perf_counter()
                response = client.query_points(
                    collection,
                    query=models.SparseVector(
                        indices=[int(index) for index in vector.indices],
                        values=[float(value) for value in vector.values],
                    ),
                    using=_SPARSE_VECTOR_NAME,
                    query_filter=query_filter,
                    limit=top_k,
                    with_payload=True,
                )
                timings["search_ms"] = (
                    time.perf_counter() - search_started
                ) * 1000.0
                points = response.points
        except Exception as exc:  # REQ-16: один запрос не валит прогон
            failures.append(
                {
                    "stage": QUERY_STAGE,
                    "query_id": query_id,
                    "error_type": type(exc).__name__,
                    "message": sanitize_message(exc, limit=_MESSAGE_LIMIT),
                    "run_id": effective_run_id,
                }
            )
            hits_by_query[query_id] = ()
            rows.append(
                {
                    "query_id": query_id,
                    "hits": [],
                    "timings": _zero_timings(),
                    "error": sanitize_message(exc, limit=_MESSAGE_LIMIT),
                }
            )
            continue

        hits = tuple(
            (str((point.payload or {}).get("chunk_id") or point.id), float(point.score))
            for point in points
        )
        scores = {passage_id: score for passage_id, score in hits}
        pairs = tuple(
            (passage_id, scores[passage_id]) for passage_id in _rank_hits(hits)
        )
        hits_by_query[query_id] = pairs
        timings["total_ms"] = timings["sparse_ms"] + timings["search_ms"]
        totals.append(timings["total_ms"])
        rows.append(
            {
                "query_id": query_id,
                "hits": [
                    {"passage_id": passage_id, "score": score}
                    for passage_id, score in pairs
                ],
                "timings": timings,
                "error": None,
            }
        )

    metrics = compute_rubq_metrics(
        [str(query.get("query_id")) for query in queries],
        subset.qrels,
        hits_by_query,
    )
    counts_after = collection_counts(client)
    info = stack.sparse.info()
    write_jsonl(out_dir / "per_query.jsonl", rows)
    write_jsonl(out_dir / "failures.jsonl", failures)
    _write_metrics_csv(out_dir / "metrics.csv", metrics)
    run: dict[str, Any] = {
        "run_id": effective_run_id,
        "stage": SPARSE_ONLY_STAGE,
        "mode": "sparse_only",
        "not_prod_path": NOT_PROD_PATH,
        "dataset": RUBQ_DATASET,
        "started_at": (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat(),
        "duration_s": round(time.perf_counter() - started, 3),
        "peak_rss_mb": peak_rss_mb(),
        "versions": versions(),
        "collection": collection,
        "config_hash": digest,
        "subset_sha256": subset.subset_sha256,
        "passages": len(subset.passages),
        "queries": metrics["queries"],
        "usable_queries": metrics["usable_queries"],
        "metrics": metrics["metrics"],
        "ci95": metrics["ci95"],
        "n_queries_without_hit": metrics["n_queries_without_hit"],
        "n_gold_in_subset": metrics["n_gold_in_subset"],
        "queries_failed": len(failures),
        "top_k": int(top_k),
        "sparse_model": str(info.model_name),
        "sparse_revision": str(info.revision or ""),
        "sparse_device": str(info.device),
        "timings": {
            "samples": len(totals),
            "p50_ms": round(_percentile(totals, 50), 3),
            "p95_ms": round(_percentile(totals, 95), 3),
        },
        "scope": {
            "session_id": filters.session_id,
            "tenant_id": filters.tenant_id,
            "space_id": filters.space_id,
        },
        "isolation": _isolation_payload(counts_before, counts_after, collection),
        "note": (
            "not_prod_path: sparse-only через query_points, без RRF; "
            "relative baseline, subset 200/5000"
        ),
    }
    write_json(out_dir / "run.json", run)
    return RubqSparseRun(run_id=effective_run_id, out_dir=out_dir, run=run)
