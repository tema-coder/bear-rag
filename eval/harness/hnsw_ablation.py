"""Абляция ``hnsw_ef`` вне прод-пути (REQ-22, TECH-8, AC-10).

``SearchService``/порт ``VectorStore`` не передают ``SearchParams``: в
прод-пути ``hnsw_ef`` не настраивается. Эта абляция вызывает
``client.query_points`` **напрямую** с ``SearchParams(hnsw_ef=...)`` и потому
явно помечена ``not_prod_path: true``. Числа попадают в отдельные
``hnsw_ef.json``/``hnsw_ef.csv`` и в отдельную подсекцию отчёта, но не в
основную таблицу retrieval.

Метрики не пересчитываются: хиты собираются в те же :class:`QueryRecord`, что
и E3, а Recall@10/20 считает :func:`eval.harness.retrieval.compute_mode_metrics`
(те же формулы, что в основном прогоне). Латентность — только время
``query_points`` (``search_ms``), p50/p95 через перцентиль E3.

Артефакты прогона ``eval/results/<run_id>/``:

* ``hnsw_ef.json`` — ``not_prod_path``, варианты ``ef`` 64/128/``null``;
* ``hnsw_ef.csv`` — те же варианты в long-format;
* ``run.json`` — тот же payload (нужен ``report --run-id``).

Тексты документов/вопросов не логируются и в артефакты не попадают.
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
from eval.harness.retrieval import (
    Query,
    QueryRecord,
    _hit_records,
    _percentile,
    _zero_timings,
    compute_mode_metrics,
)
from eval.io.jsonl import write_json
from eval.runtime import peak_rss_mb, versions
from rag_parser.core.ports import RetrievalFilters, SearchHit

__all__ = [
    "BASELINE_EF",
    "DEFAULT_EFS",
    "DEFAULT_PREFETCH",
    "DEFAULT_TOP_K",
    "HNSW_EF_STAGE",
    "NOT_PROD_PATH",
    "HnswAblationRun",
    "build_query_filter",
    "run_hnsw_ablation",
]

#: Значения ``hnsw_ef`` абляции (REQ-22).
DEFAULT_EFS: Final[tuple[int, ...]] = (64, 128)

#: Baseline — server default: ``search_params=None``.
BASELINE_EF: Final[None] = None

#: Явная пометка «не прод-путь» (TECH-8).
NOT_PROD_PATH: Final[bool] = True

#: Стадия прогона в ``run.json``.
HNSW_EF_STAGE: Final[str] = "hnsw_ef_ablation"

#: Лимиты абляции: те же, что у E3 (``top_k=20``, ``prefetch=50``).
DEFAULT_TOP_K: Final[int] = 20
DEFAULT_PREFETCH: Final[int] = 50

#: Обязательный скоуп payload (fail-closed, как в прод-пути).
_SCOPE_FIELDS: Final[tuple[str, ...]] = ("session_id", "tenant_id", "space_id")

#: Имя named-вектора dense (схема коллекции E3).
_DENSE_VECTOR_NAME: Final[str] = "dense"

#: Предел сообщения об ошибке запроса (как в E2/E3).
_MESSAGE_LIMIT: Final[int] = 2048


@dataclass(frozen=True, slots=True)
class HnswAblationRun:
    """Итог абляции: путь, payload артефактов и варианты по ``ef``."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]
    variants: tuple[Mapping[str, Any], ...]


def _validate_filters(filters: Any) -> RetrievalFilters:
    """Полный скоуп до RPC: абляция не имеет права читать без tenant/space."""
    if not isinstance(filters, RetrievalFilters):
        raise EvalConfigError(
            f"filters must be RetrievalFilters; got {type(filters).__name__}"
        )
    for name in _SCOPE_FIELDS:
        value = getattr(filters, name)
        if not isinstance(value, str) or not value.strip():
            raise EvalConfigError(
                f"RetrievalFilters.{name} is required and must be a "
                f"non-empty string; got {value!r}"
            )
    return filters


def build_query_filter(filters: RetrievalFilters) -> Any:
    """Payload-фильтр Qdrant из скоупа прогона (только ``must`` по трём полям).

    Строится локально: ``_to_filter`` прод-хранилища — приватная деталь
    инфраструктуры, а абляция не должна зависеть от прод-пути. Входной
    ``RetrievalFilters`` только читается.
    """
    from qdrant_client import models

    _validate_filters(filters)
    conditions = [
        models.FieldCondition(
            key=name, match=models.MatchValue(value=getattr(filters, name))
        )
        for name in _SCOPE_FIELDS
    ]
    return models.Filter(must=conditions)


def _search_params(ef: int | None) -> Any:
    """``SearchParams(hnsw_ef=ef)`` или ``None`` для server default."""
    if ef is None:
        return None
    from qdrant_client import models

    return models.SearchParams(hnsw_ef=int(ef))


def _normalize_efs(efs: Sequence[int | None]) -> tuple[int | None, ...]:
    """Валидирует ``--ef``: положительные int, без дублей, baseline всегда есть."""
    values: list[int | None] = []
    for ef in efs:
        if ef is None:
            if None not in values:
                values.append(None)
            continue
        if isinstance(ef, bool) or not isinstance(ef, int) or ef <= 0:
            raise EvalConfigError(f"hnsw_ef must be a positive int; got {ef!r}")
        if ef not in values:
            values.append(ef)
    if None not in values:
        values.append(None)
    return tuple(values)


def _dedupe_points(points: Sequence[Any], limit: int) -> list[Any]:
    """Первое вхождение каждого ``chunk_id`` + срез до ``limit`` (как E3)."""
    seen: set[str] = set()
    result: list[Any] = []
    for point in points:
        payload = point.payload or {}
        chunk_id = payload.get("chunk_id") or point.id
        key = str(chunk_id)
        if key in seen:
            continue
        seen.add(key)
        result.append(point)
        if len(result) >= limit:
            break
    return result


def _search_hits(points: Sequence[Any]) -> tuple[SearchHit, ...]:
    """Точки ``query_points`` → :class:`SearchHit` (payload не мутируется)."""
    hits: list[SearchHit] = []
    for point in points:
        payload = dict(point.payload or {})
        chunk_id = str(payload.get("chunk_id") or point.id)
        score = float(point.score)
        hits.append(
            SearchHit(
                chunk_id=chunk_id,
                score=score,
                payload=payload,
                dense_score=score,
            )
        )
    return tuple(hits)


def _run_variant(
    client: Any,
    collection: str,
    vectors: Sequence[Sequence[float]],
    queries: Sequence[Query],
    query_filter: Any,
    *,
    ef: int | None,
    top_k: int,
    prefetch: int,
    run_id: str,
) -> tuple[tuple[QueryRecord, ...], list[dict[str, Any]]]:
    """Один вариант ``ef``: прямой ``query_points`` на каждый вопрос.

    Ошибка запроса не валит прогон (REQ-16): запись получает ``error``, а
    строка уходит в журнал варианта.
    """
    mode = "server_default" if ef is None else f"hnsw_ef={ef}"
    records: list[QueryRecord] = []
    failures: list[dict[str, Any]] = []
    for query, vector in zip(queries, vectors):
        started = time.perf_counter()
        try:
            response = client.query_points(
                collection,
                query=[float(value) for value in vector],
                using=_DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=prefetch,
                with_payload=True,
                search_params=_search_params(ef),
            )
        except Exception as exc:  # REQ-16: один запрос не валит прогон
            records.append(
                QueryRecord(
                    question_id=query.question_id,
                    document_id=query.document_id,
                    question_type=query.question_type,
                    parent_ids=query.parent_ids,
                    answer_span=query.answer_span,
                    mode=mode,
                    hits=(),
                    timings=_zero_timings(),
                    error=sanitize_message(exc, limit=_MESSAGE_LIMIT),
                    error_type=type(exc).__name__,
                )
            )
            failures.append(
                {
                    "question_id": query.question_id,
                    "mode": mode,
                    "error_type": type(exc).__name__,
                    "run_id": run_id,
                }
            )
            continue
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        hits = _hit_records(
            _search_hits(_dedupe_points(response.points, top_k)),
            query.question_id,
        )
        timings = {
            "embedding_ms": 0.0,
            "sparse_ms": 0.0,
            "search_ms": elapsed_ms,
            "rerank_ms": 0.0,
            "total_ms": elapsed_ms,
        }
        records.append(
            QueryRecord(
                question_id=query.question_id,
                document_id=query.document_id,
                question_type=query.question_type,
                parent_ids=query.parent_ids,
                answer_span=query.answer_span,
                mode=mode,
                hits=hits,
                timings=timings,
            )
        )
    return tuple(records), failures


def _variant_payload(
    ef: int | None,
    records: Sequence[QueryRecord],
    failures: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, float],
) -> dict[str, Any]:
    """Поля варианта: ``not_prod_path``, ``ef``, recall и latency."""
    search_ms = [
        float(record.timings["search_ms"])
        for record in records
        if record.error is None
    ]
    return {
        "not_prod_path": NOT_PROD_PATH,
        "ef": ef,
        "label": "server_default" if ef is None else f"hnsw_ef={ef}",
        "recall_10": round(float(metrics.get("recall@10", 0.0)), 6),
        "recall_20": round(float(metrics.get("recall@20", 0.0)), 6),
        "p50_search_ms": round(_percentile(search_ms, 50), 3),
        "p95_search_ms": round(_percentile(search_ms, 95), 3),
        "samples": len(search_ms),
        "queries_failed": len(failures),
    }


def _write_csv(path: Path, variants: Sequence[Mapping[str, Any]]) -> None:
    """Пишет ``hnsw_ef.csv`` с той же пометкой «не прод-путь»."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        (
            "not_prod_path",
            "ef",
            "label",
            "recall_10",
            "recall_20",
            "p50_search_ms",
            "p95_search_ms",
            "samples",
            "queries_failed",
        )
    )
    for variant in variants:
        ef = variant.get("ef")
        writer.writerow(
            (
                "true" if variant.get("not_prod_path") else "false",
                "" if ef is None else ef,
                variant.get("label"),
                variant.get("recall_10"),
                variant.get("recall_20"),
                variant.get("p50_search_ms"),
                variant.get("p95_search_ms"),
                variant.get("samples"),
                variant.get("queries_failed"),
            )
        )
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def run_hnsw_ablation(
    config: EvalConfig,
    *,
    stack: Any,
    client: Any,
    queries: Sequence[Query],
    corpus_index: Any,
    index_run: Mapping[str, Any],
    filters: RetrievalFilters,
    results_dir: Path,
    collection: str | None = None,
    efs: Sequence[int | None] = DEFAULT_EFS,
    top_k: int = DEFAULT_TOP_K,
    prefetch: int = DEFAULT_PREFETCH,
    run_id: str | None = None,
    now: datetime | None = None,
) -> HnswAblationRun:
    """Абляция ``hnsw_ef`` 64/128 + baseline прямыми ``query_points``.

    Args:
        config: параметры прогона (нужны только пути/лимиты).
        stack: контур E3; используется **только** ``stack.embedding`` для
            dense-эмбеддингов вопросов (поиск идёт мимо ``SearchService``).
        client: клиент Qdrant; ``query_points`` вызывается напрямую.
        queries: принятые вопросы в стабильном порядке.
        corpus_index: снимок корпуса для ``N_rel`` (метрики E3).
        index_run: ``run.json`` прогона E3 (коллекция, скоуп, модель).
        filters: полный скоуп прогона.
        results_dir: корень ``eval/results``.
        collection: имя коллекции; ``None`` — из ``index_run``.
        efs: значения ``hnsw_ef``; baseline ``None`` добавляется всегда.
        top_k/prefetch: лимиты абляции (20/50, как E3).
        run_id: готовый идентификатор; ``None`` — из текущего UTC.
        now: момент старта (детерминированный ``run_id`` в тестах).

    Returns:
        :class:`HnswAblationRun` с payload и вариантами.

    Raises:
        EvalConfigError: некорректные аргументы/скоуп.
        EvalDataError: в ``index_run`` нет ``collection_name``/``config_hash``.
    """
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    _validate_filters(filters)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise EvalConfigError(f"top_k must be a positive int; got {top_k!r}")
    if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch <= 0:
        raise EvalConfigError(f"prefetch must be a positive int; got {prefetch!r}")
    if prefetch < top_k:
        raise EvalConfigError(
            f"prefetch ({prefetch}) must be >= top_k ({top_k})"
        )
    variants_efs = _normalize_efs(efs)
    collection_name = collection or str(index_run.get("collection_name") or "")
    if not collection_name:
        raise EvalConfigError("index run.json is missing 'collection_name'")
    digest = str(index_run.get("config_hash") or "")
    if not digest:
        raise EvalConfigError("index run.json is missing 'config_hash'")

    started = time.perf_counter()
    effective_run_id = run_id or make_run_id(
        now or datetime.now(timezone.utc), digest
    )
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    embedding_started = time.perf_counter()
    vectors = tuple(
        tuple(float(value) for value in stack.embedding.embed_query(query.question))
        for query in queries
    )
    embedding_ms = (time.perf_counter() - embedding_started) * 1000.0

    query_filter = build_query_filter(filters)
    variants: list[dict[str, Any]] = []
    for ef in variants_efs:
        records, failures = _run_variant(
            client,
            collection_name,
            vectors,
            queries,
            query_filter,
            ef=ef,
            top_k=top_k,
            prefetch=prefetch,
            run_id=effective_run_id,
        )
        metrics = compute_mode_metrics(queries, records, corpus_index)
        variants.append(
            _variant_payload(ef, records, failures, metrics.flat())
        )

    payload: dict[str, Any] = {
        "run_id": effective_run_id,
        "stage": HNSW_EF_STAGE,
        "not_prod_path": NOT_PROD_PATH,
        "started_at": (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat(),
        "duration_s": round(time.perf_counter() - started, 3),
        "collection_name": collection_name,
        "config_hash": digest,
        "chunker": str(index_run.get("chunker") or ""),
        "index_run_id": index_run.get("run_id"),
        "embedder_model": index_run.get("embedder_model"),
        "scope": {
            "session_id": filters.session_id,
            "tenant_id": filters.tenant_id,
            "space_id": filters.space_id,
        },
        "top_k": int(top_k),
        "prefetch": int(prefetch),
        "queries_total": len(queries),
        "embedding_total_ms": round(embedding_ms, 3),
        "efs": list(variants_efs),
        "variants": variants,
        "peak_rss_mb": peak_rss_mb(),
        "versions": versions(),
    }
    write_json(out_dir / "hnsw_ef.json", payload)
    _write_csv(out_dir / "hnsw_ef.csv", variants)
    # ``run.json`` нужен ``report --run-id``; стадия отдельная, поэтому
    # ``_find_index_run`` такой прогон не выберет (нет ``session_id``).
    write_json(out_dir / "run.json", payload)

    return HnswAblationRun(
        run_id=effective_run_id,
        out_dir=out_dir,
        run=payload,
        variants=tuple(variants),
    )
