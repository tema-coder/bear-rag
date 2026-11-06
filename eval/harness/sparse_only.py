"""Sparse-only абляция: поиск только по learned sparse (E7-T1).

Прод-путь ``SearchService.search`` всегда сливает dense и sparse (RRF), поэтому
«чисто MILCO» проверяется мимо него: ``client.query_points`` вызывается
**напрямую** с sparse-вектором запроса и ``using="sparse"``. Такой прогон
помечен ``not_prod_path: true`` и не попадает в основную таблицу retrieval.

Метрики — те же, что у retrieval (R@1/5/10/20, nDCG@5/10/20, MRR@10/20,
P@5/10/20) плюс parent-слой (ParentRecall/AnswerContainment@10/20). Формулы не
переписываются: используются :func:`eval.metrics.evaluate_retrieval` и
:func:`eval.metrics.evaluate_parent`.

Артефакты ``eval/results/<run_id>/``: ``sparse_only.json``,
``sparse_only.csv``, ``per_query.jsonl`` и ``run.json`` (тот же payload).
Тексты документов/вопросов не логируются: только идентификаторы, скоры и
тайминги.
"""

from __future__ import annotations

import csv
import io
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from eval.config import EvalConfig, make_run_id
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError
from eval.harness.hnsw_ablation import build_query_filter
from eval.harness.retrieval import (
    Query,
    QueryRecord,
    _hit_records,
    _percentile,
    _split_metric,
    _zero_timings,
)
from eval.io.jsonl import write_json, write_jsonl
from eval.metrics import (
    CorpusIndex,
    GoldQuestion,
    evaluate_parent,
    evaluate_retrieval,
)
from eval.runtime import peak_rss_mb, versions
from rag_parser.core.ports import RetrievalFilters, SearchHit

__all__ = [
    "DEFAULT_TOP_K",
    "NOT_PROD_PATH",
    "SPARSE_ONLY_STAGE",
    "SparseOnlyRun",
    "run_sparse_only",
]

#: Глубина sparse-выдачи (та же, что у retrieval E3).
DEFAULT_TOP_K: Final[int] = 20

#: Явная пометка «не прод-путь» (TECH-8).
NOT_PROD_PATH: Final[bool] = True

#: Стадия в ``run.json``.
SPARSE_ONLY_STAGE: Final[str] = "sparse_only_ablation"

#: Имя named-вектора sparse в схеме eval-коллекции.
_SPARSE_VECTOR_NAME: Final[str] = "sparse"

#: ``mode`` в записях прогона (отдельно от hybrid/dense_only).
_MODE: Final[str] = "sparse_only"

#: Срезы метрик: ровно те, что просил владелец (E6-T2/E7-T1).
_RETRIEVAL_KS: Final[tuple[int, ...]] = (1, 5, 10, 20)
_NDCG_KS: Final[tuple[int, ...]] = (5, 10, 20)
_MRR_KS: Final[tuple[int, ...]] = (10, 20)
_PARENT_KS: Final[tuple[int, ...]] = (10, 20)

#: Предел сообщения об ошибке запроса (как в E2/E3).
_MESSAGE_LIMIT: Final[int] = 2048


@dataclass(frozen=True, slots=True)
class SparseOnlyRun:
    """Итог sparse-only прогона: идентификатор, каталог и payload."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]


def _dedupe_points(points: Sequence[Any], limit: int) -> list[Any]:
    """Первое вхождение каждого ``chunk_id`` + срез до ``limit`` (как E3)."""
    seen: set[str] = set()
    result: list[Any] = []
    for point in points:
        payload = point.payload or {}
        key = str(payload.get("chunk_id") or point.id)
        if key in seen:
            continue
        seen.add(key)
        result.append(point)
        if len(result) >= limit:
            break
    return result


def _search_hits(points: Sequence[Any]) -> tuple[SearchHit, ...]:
    """Точки ``query_points`` → ``SearchHit`` (payload только копируется)."""
    hits: list[SearchHit] = []
    for point in points:
        payload = dict(point.payload or {})
        score = float(point.score)
        hits.append(
            SearchHit(
                chunk_id=str(payload.get("chunk_id") or point.id),
                score=score,
                payload=payload,
                dense_score=None,
                sparse_score=score,
            )
        )
    return tuple(hits)


def _gold(queries: Sequence[Query]) -> tuple[GoldQuestion, ...]:
    """Голд-вопросы из принятых эталонов (как :func:`compute_mode_metrics`)."""
    return tuple(
        GoldQuestion(
            question_id=query.question_id,
            document_id=query.document_id,
            parent_ids=query.parent_ids,
            answer_span=query.answer_span,
        )
        for query in queries
    )


def _metrics(
    queries: Sequence[Query],
    records: Sequence[QueryRecord],
    corpus_index: CorpusIndex,
) -> dict[str, float]:
    """Плоские retrieval + parent метрики (те же формулы, что в E3/E6)."""
    gold = _gold(queries)
    hits_by_question = {
        record.question_id: tuple(hit.hit for hit in record.hits)
        for record in records
    }
    retrieval = evaluate_retrieval(
        gold,
        hits_by_question,
        corpus_index,
        ks=_RETRIEVAL_KS,
        ndcg_ks=_NDCG_KS,
        mrr_ks=_MRR_KS,
        by_format={query.question_id: query.format for query in queries},
        by_document={query.question_id: query.document_id for query in queries},
    )
    parent = evaluate_parent(
        gold,
        hits_by_question,
        corpus_index,
        {},
        ks=_PARENT_KS,
    )
    return {**retrieval.flat(), **parent.flat()}


def _run_queries(
    client: Any,
    collection: str,
    queries: Sequence[Query],
    sparse: Any,
    query_filter: Any,
    *,
    top_k: int,
) -> tuple[tuple[QueryRecord, ...], list[dict[str, Any]], int]:
    """Кодирует вопросы и ищет прямыми ``query_points`` (по одному на вопрос)."""
    records: list[QueryRecord] = []
    failures: list[dict[str, Any]] = []
    empty_vectors = 0
    for query in queries:
        sparse_started = time.perf_counter()
        try:
            vector = sparse.encode_query(query.question)
        except Exception as exc:  # REQ-16: один запрос не валит прогон
            records.append(
                QueryRecord(
                    question_id=query.question_id,
                    document_id=query.document_id,
                    question_type=query.question_type,
                    parent_ids=query.parent_ids,
                    answer_span=query.answer_span,
                    mode=_MODE,
                    hits=(),
                    timings=_zero_timings(),
                    error=sanitize_message(exc, limit=_MESSAGE_LIMIT),
                    error_type=type(exc).__name__,
                )
            )
            failures.append(
                {
                    "question_id": query.question_id,
                    "mode": _MODE,
                    "error_type": type(exc).__name__,
                }
            )
            continue
        sparse_ms = (time.perf_counter() - sparse_started) * 1000.0
        if not vector.indices:
            # Пустой sparse-вектор — не ошибка RPC, а пустая выдача.
            empty_vectors += 1
            records.append(
                QueryRecord(
                    question_id=query.question_id,
                    document_id=query.document_id,
                    question_type=query.question_type,
                    parent_ids=query.parent_ids,
                    answer_span=query.answer_span,
                    mode=_MODE,
                    hits=(),
                    timings={
                        "embedding_ms": 0.0,
                        "sparse_ms": sparse_ms,
                        "search_ms": 0.0,
                        "rerank_ms": 0.0,
                        "total_ms": sparse_ms,
                    },
                )
            )
            continue

        started = time.perf_counter()
        try:
            from qdrant_client import models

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
        except Exception as exc:  # REQ-16: один запрос не валит прогон
            records.append(
                QueryRecord(
                    question_id=query.question_id,
                    document_id=query.document_id,
                    question_type=query.question_type,
                    parent_ids=query.parent_ids,
                    answer_span=query.answer_span,
                    mode=_MODE,
                    hits=(),
                    timings=_zero_timings(),
                    error=sanitize_message(exc, limit=_MESSAGE_LIMIT),
                    error_type=type(exc).__name__,
                )
            )
            failures.append(
                {
                    "question_id": query.question_id,
                    "mode": _MODE,
                    "error_type": type(exc).__name__,
                }
            )
            continue
        search_ms = (time.perf_counter() - started) * 1000.0
        hits = _hit_records(
            _search_hits(_dedupe_points(response.points, top_k)),
            query.question_id,
        )
        records.append(
            QueryRecord(
                question_id=query.question_id,
                document_id=query.document_id,
                question_type=query.question_type,
                parent_ids=query.parent_ids,
                answer_span=query.answer_span,
                mode=_MODE,
                hits=hits,
                timings={
                    "embedding_ms": 0.0,
                    "sparse_ms": sparse_ms,
                    "search_ms": search_ms,
                    "rerank_ms": 0.0,
                    "total_ms": sparse_ms + search_ms,
                },
            )
        )
    return tuple(records), failures, empty_vectors


def _latency(records: Sequence[QueryRecord]) -> dict[str, Any]:
    """p50/p95 по компонентам запроса (только успешные записи)."""
    successful = [record for record in records if record.error is None]
    payload: dict[str, Any] = {"samples": len(successful)}
    for field in ("sparse_ms", "search_ms", "total_ms"):
        values = [float(record.timings[field]) for record in successful]
        payload[f"p50_{field}"] = round(_percentile(values, 50), 3)
        payload[f"p95_{field}"] = round(_percentile(values, 95), 3)
    return payload


def _write_csv(path: Path, metrics: Mapping[str, float], queries: int) -> None:
    """Long-format ``metric,k,value,n`` (как ``metrics.csv`` E3)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("mode", "scope", "metric", "k", "value", "n"))
    for name in sorted(metrics):
        metric, k = _split_metric(name)
        writer.writerow(
            (
                _MODE,
                "overall",
                metric,
                "" if k is None else k,
                round(float(metrics[name]), 6),
                queries,
            )
        )
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def run_sparse_only(
    config: EvalConfig,
    *,
    stack: Any,
    client: Any,
    queries: Sequence[Query],
    corpus_index: CorpusIndex,
    index_run: Mapping[str, Any],
    filters: RetrievalFilters,
    results_dir: Path,
    collection: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    run_id: str | None = None,
    now: datetime | None = None,
) -> SparseOnlyRun:
    """Sparse-only абляция прямыми ``query_points`` (``not_prod_path``).

    Args:
        config: параметры прогона (пути/лимиты).
        stack: контур E3; используется только ``stack.sparse`` для запросов.
        client: клиент Qdrant (``query_points`` вызывается напрямую).
        queries: принятые вопросы в стабильном порядке.
        corpus_index: снимок корпуса для R@k/nDCG и parent-метрик.
        index_run: ``run.json`` индексации (коллекция, скоуп, ``config_hash``).
        filters: полный скоуп прогона.
        results_dir: корень ``eval/results``.
        collection: явное имя коллекции (``--design``); иначе из ``index_run``.
        top_k: глубина выдачи (20).
        run_id: готовый идентификатор; ``None`` — из текущего UTC.
        now: момент старта (детерминированный ``run_id`` в тестах).

    Returns:
        :class:`SparseOnlyRun` с payload артефактов.

    Raises:
        EvalConfigError: некорректные аргументы/скоуп.
        EvalDataError: в ``index_run`` нет ``collection_name``/``config_hash``.
    """
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise EvalConfigError(f"top_k must be a positive int; got {top_k!r}")
    for required in ("session_id", "tenant_id", "space_id"):
        value = getattr(filters, required, None)
        if not isinstance(value, str) or not value.strip():
            raise EvalConfigError(
                f"RetrievalFilters.{required} is required and must be a "
                f"non-empty string; got {value!r}"
            )
    collection_name = collection or str(index_run.get("collection_name") or "")
    if not collection_name:
        raise EvalConfigError("index run.json is missing 'collection_name'")
    if not collection_name.startswith("rag_eval_"):
        raise EvalConfigError(
            f"sparse-only reads only rag_eval_* collections; got {collection_name!r}"
        )
    digest = str(index_run.get("config_hash") or "")
    if not digest:
        raise EvalConfigError("index run.json is missing 'config_hash'")

    started = time.perf_counter()
    effective_run_id = run_id or make_run_id(
        now or datetime.now(timezone.utc), digest
    )
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    query_filter = build_query_filter(filters)
    records, failures, empty_vectors = _run_queries(
        client,
        collection_name,
        queries,
        stack.sparse,
        query_filter,
        top_k=top_k,
    )
    metrics = _metrics(queries, records, corpus_index)
    info = stack.sparse.info() if hasattr(stack.sparse, "info") else None
    weights = getattr(stack.sparse, "weights", None)
    weights_sha256 = getattr(stack.sparse, "weights_sha256", None)

    payload: dict[str, Any] = {
        "run_id": effective_run_id,
        "stage": SPARSE_ONLY_STAGE,
        "not_prod_path": NOT_PROD_PATH,
        "started_at": (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat(),
        "duration_s": round(time.perf_counter() - started, 3),
        "collection_name": collection_name,
        "config_hash": digest,
        "chunker": str(index_run.get("chunker") or ""),
        "index_run_id": index_run.get("run_id"),
        "sparse_model": info.model_name if info is not None else None,
        "sparse_revision": info.revision if info is not None else None,
        "index_sparse_model": index_run.get("sparse_model"),
        "index_sparse_revision": index_run.get("sparse_revision"),
        "sparse_model_matches_index": (
            info is not None
            and str(info.model_name) == str(index_run.get("sparse_model"))
        ),
        "sparse_device": info.device if info is not None else None,
        "sparse_max_tokens": info.max_tokens if info is not None else None,
        "weights_sha256": weights_sha256,
        "weights": weights,
        "scope": {
            "session_id": filters.session_id,
            "tenant_id": filters.tenant_id,
            "space_id": filters.space_id,
        },
        "top_k": int(top_k),
        "queries_total": len(queries),
        "queries_failed": len(failures),
        "empty_sparse_queries": empty_vectors,
        "latency": _latency(records),
        "metrics": {name: round(float(value), 6) for name, value in metrics.items()},
        "failures": failures,
        "peak_rss_mb": peak_rss_mb(),
        "versions": versions(),
    }
    write_json(out_dir / "sparse_only.json", payload)
    _write_csv(out_dir / "sparse_only.csv", metrics, len(queries))
    write_jsonl(
        out_dir / "per_query.jsonl", [record.to_row() for record in records]
    )
    # ``run.json`` нужен единому просмотру артефактов; top-level ``session_id``
    # не пишется, поэтому ``_find_index_run`` такой прогон не выберет.
    write_json(out_dir / "run.json", payload)

    return SparseOnlyRun(run_id=effective_run_id, out_dir=out_dir, run=payload)
