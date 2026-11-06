"""Реранк 20/30/50: 9 точек, бюджет-гард и p50/p95 (REQ-10, AC-6, RISK-8).

Эксперимент измеряет **прод-путь** :meth:`SearchService.search` с
``use_rerank=True`` и ``rerank_candidates=c``: харнесс не реализует свой цикл
реранка и не пересчитывает скоры (RISK-12). Сетка — 3 кандидата × 3 повтора
= 9 точек, в каждой 20 стратифицированных вопросов. Три прогревочных запроса
прогревают модель, но **не** попадают в статистику.

Стратификация: 20 вопросов отбираются детерминированно (``seed``) по
парам (``format``, ``question_type``), чтобы покрыть форматы документов и
типы вопросов. Список ``question_ids`` фиксируется в ``run.json``.

Бюджет-гард: после первого повтора прогноз ``first_repeat × repeats``
сравнивается с 110 минутами; при превышении остаётся 2 повтора с явной
пометкой в ``budget_guard``.

RSS-guard (RISK-8): перед реранк-фазой и после прогрева проверяется
``VmHWM``; при ≥ 9 ГБ прогон прерывается с ``status: blocked_memory`` в
``run.json`` и ненулевым кодом CLI, не дожидаясь OOM-killer.

Артефакты ``eval/results/<run_id>/``:

* ``rerank.json`` — 9 точек × 20 запросов × повторы, агрегаты и записи;
* ``rerank.csv`` — точка → p50/p95 ``rerank_ms``/``total_ms`` + метрики;
* ``run.json`` — тот же payload + секция ``rerank`` (REQ-10).

Тексты документов не логируются: в артефакты попадают только идентификаторы,
скоры и тайминги.
"""

from __future__ import annotations

import csv
import io
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from eval.config import EvalConfig, make_run_id
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError, EvalDataError, EvalMemoryError
from eval.harness.retrieval import (
    Query,
    QueryRecord,
    _hit_records,
    _percentile,
    _validate_timings,
    _zero_timings,
    compute_mode_metrics,
)
from eval.io.jsonl import write_json
from eval.metrics import CorpusIndex
from eval.runtime import peak_rss_mb, versions
from rag_parser.core.ports import RetrievalFilters

__all__ = [
    "DEFAULT_BUDGET_MINUTES",
    "DEFAULT_CANDIDATES",
    "DEFAULT_PREFETCH",
    "DEFAULT_REPEATS",
    "DEFAULT_RSS_LIMIT_MB",
    "DEFAULT_TOP_K",
    "DEFAULT_WARMUP",
    "RERANK_STAGE",
    "RerankRecord",
    "RerankRun",
    "run_rerank_matrix",
    "select_rerank_questions",
    "summarize",
]

#: Сетка кандидатов реранка (REQ-10, AC-6).
DEFAULT_CANDIDATES: Final[tuple[int, ...]] = (20, 30, 50)

#: Повторов на точку; 3 прогревочных запроса вне статистики.
DEFAULT_REPEATS: Final[int] = 3
DEFAULT_WARMUP: Final[int] = 3

#: Лимиты прод-пути для эксперимента (REQ-10).
DEFAULT_PREFETCH: Final[int] = 50
DEFAULT_TOP_K: Final[int] = 10

#: Бюджет-гард: прогноз дольше 110 минут → 2 повтора с пометкой.
DEFAULT_BUDGET_MINUTES: Final[float] = 110.0

#: RSS-guard до фазы реранка (RISK-8, машина 14 GiB).
DEFAULT_RSS_LIMIT_MB: Final[float] = 9000.0

#: Стадия прогона в ``run.json``.
RERANK_STAGE: Final[str] = "rerank"

#: Предел сообщения об ошибке запроса (как в E2/E3).
_MESSAGE_LIMIT: Final[int] = 2048


@dataclass(frozen=True, slots=True)
class RerankRecord:
    """Один вызов ``search``: точка (кандидат × повтор) + вопрос."""

    candidate: int
    repeat: int
    query: Query
    record: QueryRecord

    def to_row(self) -> dict[str, Any]:
        """Строка ``rerank.json``: идентификаторы, тайминги, хиты, ошибка."""
        return {
            "candidate": self.candidate,
            "repeat": self.repeat,
            "format": self.query.format,
            **self.record.to_row(),
        }


@dataclass(frozen=True, slots=True)
class RerankRun:
    """Итог ``run_rerank_matrix``: путь, payload, таблица и записи."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]
    table: tuple[Mapping[str, Any], ...]
    records: tuple[RerankRecord, ...]
    status: str = "ok"


def _label_fields(item: Any) -> tuple[str, str, str]:
    """``question_id``/``format``/``question_type`` из ``Query``/``Label``/dict."""
    if isinstance(item, Mapping):
        question_id = item.get("question_id")
        format_name = item.get("format", "unknown")
        question_type = item.get("question_type", "unknown")
    else:
        question_id = getattr(item, "question_id", None)
        format_name = getattr(item, "format", "unknown")
        question_type = getattr(item, "question_type", "unknown")
    if not isinstance(question_id, str) or not question_id.strip():
        raise EvalDataError("question item must have a non-empty question_id")
    return (
        question_id,
        str(format_name or "unknown"),
        str(question_type or "unknown"),
    )


def select_rerank_questions(
    labels: Sequence[Any], *, n: int = 20, seed: int = 42
) -> tuple[str, ...]:
    """Детерминированный стратифицированный отбор ``n`` вопросов (REQ-10).

    Вопросы группируются по (``format``, ``question_type``) и набираются
    по кругу: сначала по одному из каждой страты, затем второй круг и т.д.
    Поэтому при ``n`` ≤ числа страт набор покрывает максимум форматов и все
    типы. Порядок страт и вопросов внутри страты перемешивается ``seed``;
    результат сортирован по ``question_id``.

    Args:
        labels: вопросы (``Query``/``Label`` или словари с полями
            ``question_id``/``format``/``question_type``).
        n: сколько вопросов отобрать (по умолчанию 20).
        seed: seed перемешивания (по умолчанию 42).

    Returns:
        Кортеж ``question_id`` длиной ``min(n, len(labels))``, сортированный.

    Raises:
        EvalConfigError: ``n``/``seed`` некорректны или вход пуст.
        EvalDataError: у элемента нет ``question_id``.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise EvalConfigError(f"n must be a positive int; got {n!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise EvalConfigError(f"seed must be a non-negative int; got {seed!r}")

    groups: dict[tuple[str, str], list[str]] = {}
    seen: set[str] = set()
    for item in labels:
        question_id, format_name, question_type = _label_fields(item)
        if question_id in seen:
            continue
        seen.add(question_id)
        groups.setdefault((format_name, question_type), []).append(question_id)
    if not groups:
        raise EvalConfigError("labels must contain at least one question")

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[str]] = {}
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        strata[key] = ids
    keys = list(strata)
    rng.shuffle(keys)

    selected: list[str] = []
    cursor = {key: 0 for key in keys}
    while len(selected) < n:
        progressed = False
        for key in keys:
            index = cursor[key]
            if index >= len(strata[key]):
                continue
            selected.append(strata[key][index])
            cursor[key] = index + 1
            progressed = True
            if len(selected) >= n:
                break
        if not progressed:
            break
    return tuple(sorted(selected))


def _latency(records: Sequence[RerankRecord]) -> dict[str, Any]:
    """p50/p95 ``rerank_ms``/``total_ms`` по успешным вызовам точки."""
    successful = [item for item in records if item.record.error is None]
    rerank = [float(item.record.timings["rerank_ms"]) for item in successful]
    total = [float(item.record.timings["total_ms"]) for item in successful]
    return {
        "samples": len(successful),
        "rerank_p50_ms": round(_percentile(rerank, 50), 3),
        "rerank_p95_ms": round(_percentile(rerank, 95), 3),
        "total_p50_ms": round(_percentile(total, 50), 3),
        "total_p95_ms": round(_percentile(total, 95), 3),
        "queries_failed": len(records) - len(successful),
    }


def summarize(
    records: Sequence[RerankRecord],
    questions: Sequence[Query],
    corpus_index: CorpusIndex,
    *,
    candidates: Sequence[int] = DEFAULT_CANDIDATES,
    repeats_used: int = DEFAULT_REPEATS,
    budget_guard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Агрегирует записи: таблица 9 точек и сводка по кандидатам (AC-6).

    Метрики качества (nDCG@10/Recall@10) считаются по **первому** повтору:
    реранк детерминирован, а повторы нужны только для таймингов. Входные
    записи не мутируются.

    Args:
        records: все вызовы матрицы.
        questions: 20 отобранных вопросов в стабильном порядке.
        corpus_index: снимок корпуса для ``N_rel`` nDCG.
        candidates: кандидаты сетки.
        repeats_used: фактическое число повторов.
        budget_guard: пометка бюджет-гарда (``None`` — не считался).

    Returns:
        Новый словарь ``table``/``by_candidate``/``repeats_used``/
        ``budget_guard``/``metrics_repeat``.
    """
    metrics_by_candidate: dict[int, dict[str, float]] = {}
    for candidate in candidates:
        point_records = [
            item.record
            for item in records
            if item.candidate == candidate and item.repeat == 1
        ]
        metrics_by_candidate[candidate] = compute_mode_metrics(
            questions, point_records, corpus_index
        ).flat()

    table: list[dict[str, Any]] = []
    for candidate in candidates:
        for repeat in range(1, repeats_used + 1):
            point = [
                item
                for item in records
                if item.candidate == candidate and item.repeat == repeat
            ]
            metrics = metrics_by_candidate[candidate]
            table.append(
                {
                    "candidate": int(candidate),
                    "repeat": int(repeat),
                    **_latency(point),
                    "ndcg_10": round(float(metrics.get("ndcg@10", 0.0)), 6),
                    "recall_10": round(float(metrics.get("recall@10", 0.0)), 6),
                }
            )

    by_candidate: list[dict[str, Any]] = []
    for candidate in candidates:
        point = [item for item in records if item.candidate == candidate]
        metrics = metrics_by_candidate[candidate]
        by_candidate.append(
            {
                "candidate": int(candidate),
                **_latency(point),
                "ndcg_10": round(float(metrics.get("ndcg@10", 0.0)), 6),
                "recall_10": round(float(metrics.get("recall@10", 0.0)), 6),
            }
        )

    return {
        "metrics_repeat": 1,
        "repeats_used": int(repeats_used),
        "budget_guard": dict(budget_guard) if budget_guard is not None else None,
        "table": table,
        "by_candidate": by_candidate,
    }


def _write_csv(path: Path, table: Sequence[Mapping[str, Any]]) -> None:
    """Пишет ``rerank.csv``: точка → p50/p95 + nDCG@10/Recall@10."""
    columns = (
        "candidate",
        "repeat",
        "samples",
        "rerank_p50_ms",
        "rerank_p95_ms",
        "total_p50_ms",
        "total_p95_ms",
        "ndcg_10",
        "recall_10",
        "queries_failed",
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in table:
        writer.writerow([row.get(column, "") for column in columns])
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def _reranker_payload(reranker: Any) -> dict[str, Any] | None:
    """Метаданные модели реранкера без загрузки весов."""
    if reranker is None:
        return None
    try:
        info = reranker.info()
    except Exception:  # диагностика не должна ронять прогон
        return {"model_name": getattr(reranker, "model_name", None)}
    return {
        "provider": info.provider,
        "model_name": info.model_name,
        "revision": info.revision,
        "device": info.device,
        "dtype": info.dtype,
        "max_tokens": info.max_tokens,
        "loaded": info.loaded,
    }


def _strata(questions: Sequence[Query]) -> dict[str, int]:
    """Число вопросов по (формат, тип) — диагностика покрытия."""
    counts: dict[str, int] = {}
    for query in questions:
        key = f"format={query.format}|type={query.question_type}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _validate_args(
    questions: Sequence[Query],
    *,
    candidates: Sequence[int],
    repeats: int,
    warmup: int,
    prefetch: int,
    top_k: int,
    filters: Any,
) -> tuple[int, ...]:
    """Проверяет лимиты и возвращает нормализованных кандидатов."""
    if not isinstance(filters, RetrievalFilters):
        raise EvalConfigError(
            f"filters must be RetrievalFilters; got {type(filters).__name__}"
        )
    if not questions:
        raise EvalConfigError("questions must not be empty")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise EvalConfigError(f"repeats must be a positive int; got {repeats!r}")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise EvalConfigError(f"warmup must be a non-negative int; got {warmup!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise EvalConfigError(f"top_k must be a positive int; got {top_k!r}")
    if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch <= 0:
        raise EvalConfigError(f"prefetch must be a positive int; got {prefetch!r}")
    if prefetch < top_k:
        raise EvalConfigError(
            f"prefetch ({prefetch}) must be >= top_k ({top_k})"
        )
    normalized: list[int] = []
    for candidate in candidates:
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int)
            or candidate <= 0
        ):
            raise EvalConfigError(
                f"candidate must be a positive int; got {candidate!r}"
            )
        if candidate not in normalized:
            normalized.append(candidate)
    if not normalized:
        raise EvalConfigError("candidates must not be empty")
    return tuple(normalized)


def _blocked_payload(
    *,
    run_id: str,
    started_at: datetime,
    index_run: Mapping[str, Any],
    collection: str,
    digest: str,
    questions: Sequence[Query],
    candidates: Sequence[int],
    repeats: int,
    warmup: int,
    prefetch: int,
    top_k: int,
    peak: float,
    limit_mb: float,
    stage: str,
    error: str,
) -> dict[str, Any]:
    """``run.json`` прерванного RSS-guard прогона (диагностика, RISK-8)."""
    return {
        "run_id": run_id,
        "stage": RERANK_STAGE,
        "status": "blocked_memory",
        "started_at": started_at.astimezone(timezone.utc).isoformat(),
        "duration_s": 0.0,
        "collection_name": collection,
        "config_hash": digest,
        "chunker": str(index_run.get("chunker") or ""),
        "index_run_id": index_run.get("run_id"),
        "peak_rss_mb": round(float(peak), 3),
        "rss_limit_mb": float(limit_mb),
        "guard_stage": stage,
        "error": error,
        "rerank": {
            "questions": [query.question_id for query in questions],
            "candidates": [int(value) for value in candidates],
            "repeats_requested": int(repeats),
            "repeats_used": 0,
            "budget_guard": None,
            "warmup": int(warmup),
            "top_k": int(top_k),
            "prefetch": int(prefetch),
            "table": [],
            "by_candidate": [],
        },
        "versions": versions(),
    }


def run_rerank_matrix(
    stack: Any,
    questions: Sequence[Query],
    *,
    filters: RetrievalFilters,
    config: EvalConfig,
    corpus_index: CorpusIndex,
    index_run: Mapping[str, Any],
    results_dir: Path,
    candidates: Sequence[int] = DEFAULT_CANDIDATES,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    prefetch: int = DEFAULT_PREFETCH,
    top_k: int = DEFAULT_TOP_K,
    rss_limit_mb: float = DEFAULT_RSS_LIMIT_MB,
    budget_minutes: float = DEFAULT_BUDGET_MINUTES,
    reranker: Any = None,
    run_id: str | None = None,
    now: datetime | None = None,
) -> RerankRun:
    """Гоняет 3 кандидата × повторы × вопросы через ``SearchService``.

    Args:
        stack: контур E3 с реранкером в ``SearchService``.
        questions: 20 стратифицированных вопросов в стабильном порядке.
        filters: полный скоуп прогона (тот же, что при индексации).
        config: параметры прогона (пути/seed; лимиты — аргументы ниже).
        corpus_index: снимок корпуса для метрик nDCG/Recall.
        index_run: ``run.json`` индексации (коллекция, ``config_hash``, скоуп).
        results_dir: корень ``eval/results``.
        candidates: кандидаты сетки (по умолчанию 20/30/50).
        repeats: повторов на точку (по умолчанию 3).
        warmup: прогревочных запросов вне статистики (по умолчанию 3).
        prefetch: кандидатов из каждой ветки (50).
        top_k: лимит выдачи (10).
        rss_limit_mb: порог RSS-guard (9000 МБ).
        budget_minutes: бюджет прогона (110 минут).
        reranker: объект реранкера для метаданных; ``None`` — из ``stack``.
        run_id: готовый идентификатор; ``None`` — из текущего UTC.
        now: момент старта (детерминированный ``run_id`` в тестах).

    Returns:
        :class:`RerankRun` с payload, таблицей и записями.

    Raises:
        EvalConfigError: некорректные аргументы/лимиты.
        EvalMemoryError: RSS-guard сработал до или после прогрева.
        EvalRunError: нарушен контракт таймингов (``total_ms < sum``).
    """
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    candidates_tuple = _validate_args(
        questions,
        candidates=candidates,
        repeats=repeats,
        warmup=warmup,
        prefetch=prefetch,
        top_k=top_k,
        filters=filters,
    )
    if isinstance(budget_minutes, bool) or not isinstance(
        budget_minutes, (int, float)
    ):
        raise EvalConfigError("budget_minutes must be a number")
    if float(budget_minutes) <= 0.0:
        raise EvalConfigError("budget_minutes must be positive")
    if isinstance(rss_limit_mb, bool) or not isinstance(
        rss_limit_mb, (int, float)
    ):
        raise EvalConfigError("rss_limit_mb must be a number")
    if float(rss_limit_mb) <= 0.0:
        raise EvalConfigError("rss_limit_mb must be positive")

    collection = str(index_run.get("collection_name") or "")
    if not collection:
        raise EvalConfigError("index run.json is missing 'collection_name'")
    digest = str(index_run.get("config_hash") or "")
    if not digest:
        raise EvalConfigError("index run.json is missing 'config_hash'")

    started_wall = now or datetime.now(timezone.utc)
    started = time.perf_counter()
    effective_run_id = run_id or make_run_id(started_wall, digest)
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model = reranker if reranker is not None else getattr(stack.search, "_reranker", None)

    def _guard(stage: str) -> float:
        peak = peak_rss_mb()
        if peak >= float(rss_limit_mb):
            message = (
                f"memory guard tripped at stage {stage!r}: VmHWM={peak:.0f} MB "
                f">= limit {float(rss_limit_mb):.0f} MB; "
                "rerank phase aborted before OOM-killer"
            )
            payload = _blocked_payload(
                run_id=effective_run_id,
                started_at=started_wall,
                index_run=index_run,
                collection=collection,
                digest=digest,
                questions=questions,
                candidates=candidates_tuple,
                repeats=repeats,
                warmup=warmup,
                prefetch=prefetch,
                top_k=top_k,
                peak=peak,
                limit_mb=float(rss_limit_mb),
                stage=stage,
                error=message,
            )
            write_json(out_dir / "run.json", payload)
            write_json(out_dir / "rerank.json", payload)
            raise EvalMemoryError(message)
        return peak

    # --- 0. RSS-guard до реранк-фазы (RISK-8) -------------------------- #
    _guard("before_rerank")

    # --- 1. Прогрев: 3 запроса вне статистики -------------------------- #
    warmup_questions = [
        questions[index % len(questions)] for index in range(int(warmup))
    ]
    warmup_samples: list[dict[str, Any]] = []
    warm_candidate = max(candidates_tuple)
    for query in warmup_questions:
        try:
            result = stack.search.search(
                query.question,
                filters,
                top_k=top_k,
                prefetch=prefetch,
                use_rerank=True,
                rerank_candidates=warm_candidate,
            )
        except Exception as exc:  # REQ-16: прогрев не валит прогон
            warmup_samples.append(
                {
                    "question_id": query.question_id,
                    "error": sanitize_message(exc, limit=_MESSAGE_LIMIT),
                }
            )
            continue
        warmup_samples.append(
            {
                "question_id": query.question_id,
                "rerank_ms": round(float(result.timings.rerank_ms), 3),
                "total_ms": round(float(result.timings.total_ms), 3),
            }
        )

    # --- 1b. RSS-guard после загрузки модели --------------------------- #
    _guard("after_warmup")

    # --- 2. Измерения: повтор → кандидат → вопрос ---------------------- #
    records: list[RerankRecord] = []
    failures: list[dict[str, Any]] = []
    repeats_planned = int(repeats)
    repeats_used = int(repeats)
    budget_guard: dict[str, Any] = {
        "triggered": False,
        "budget_minutes": float(budget_minutes),
        "repeats_requested": int(repeats),
        "repeats_used": int(repeats),
        "first_repeat_seconds": None,
        "forecast_minutes": None,
        "note": None,
    }

    repeat_index = 1
    while repeat_index <= repeats_planned:
        for candidate in candidates_tuple:
            for query in questions:
                mode = f"rerank_candidates={candidate}"
                try:
                    result = stack.search.search(
                        query.question,
                        filters,
                        top_k=top_k,
                        prefetch=prefetch,
                        use_rerank=True,
                        rerank_candidates=candidate,
                    )
                except Exception as exc:  # REQ-16: один запрос не валит прогон
                    records.append(
                        RerankRecord(
                            candidate=candidate,
                            repeat=repeat_index,
                            query=query,
                            record=QueryRecord(
                                question_id=query.question_id,
                                document_id=query.document_id,
                                question_type=query.question_type,
                                parent_ids=query.parent_ids,
                                answer_span=query.answer_span,
                                mode=mode,
                                hits=(),
                                timings=_zero_timings(),
                                error=sanitize_message(
                                    exc, limit=_MESSAGE_LIMIT
                                ),
                                error_type=type(exc).__name__,
                            ),
                        )
                    )
                    failures.append(
                        {
                            "stage": RERANK_STAGE,
                            "candidate": candidate,
                            "repeat": repeat_index,
                            "question_id": query.question_id,
                            "error_type": type(exc).__name__,
                            "message": sanitize_message(
                                exc, limit=_MESSAGE_LIMIT
                            ),
                            "run_id": effective_run_id,
                        }
                    )
                    continue
                timings = _validate_timings(result.timings, query.question_id)
                hits = _hit_records(result.hits, query.question_id)
                records.append(
                    RerankRecord(
                        candidate=candidate,
                        repeat=repeat_index,
                        query=query,
                        record=QueryRecord(
                            question_id=query.question_id,
                            document_id=query.document_id,
                            question_type=query.question_type,
                            parent_ids=query.parent_ids,
                            answer_span=query.answer_span,
                            mode=mode,
                            hits=hits,
                            timings=timings,
                        ),
                    )
                )

        # --- 2b. Бюджет-гард по первому повтору ------------------------ #
        if repeat_index == 1:
            first_total_ms = sum(
                float(item.record.timings["total_ms"])
                for item in records
                if item.repeat == 1 and item.record.error is None
            )
            first_seconds = first_total_ms / 1000.0
            forecast_seconds = first_seconds * int(repeats)
            forecast_minutes = forecast_seconds / 60.0
            budget_guard["first_repeat_seconds"] = round(first_seconds, 3)
            budget_guard["forecast_minutes"] = round(forecast_minutes, 3)
            if (
                forecast_minutes > float(budget_minutes)
                and repeats_planned > 2
            ):
                repeats_planned = 2
                repeats_used = 2
                budget_guard["triggered"] = True
                budget_guard["repeats_used"] = 2
                budget_guard["note"] = (
                    f"forecast {forecast_minutes:.1f} min > budget "
                    f"{float(budget_minutes):.1f} min; using 2 repeats"
                )
        repeat_index += 1

    # --- 3. Агрегаты и артефакты --------------------------------------- #
    summary = summarize(
        records,
        questions,
        corpus_index,
        candidates=candidates_tuple,
        repeats_used=repeats_used,
        budget_guard=budget_guard,
    )
    rerank_section: dict[str, Any] = {
        "questions": [query.question_id for query in questions],
        "candidates": [int(value) for value in candidates_tuple],
        "repeats_requested": int(repeats),
        "repeats_used": int(repeats_used),
        "budget_guard": budget_guard,
        "warmup": {
            "queries": int(warmup),
            "excluded_from_stats": True,
            "samples": warmup_samples,
        },
        "top_k": int(top_k),
        "prefetch": int(prefetch),
        "question_strata": _strata(questions),
        "reranker": _reranker_payload(model),
        "table": summary["table"],
        "by_candidate": summary["by_candidate"],
        "metrics_repeat": summary["metrics_repeat"],
    }
    payload: dict[str, Any] = {
        "run_id": effective_run_id,
        "stage": RERANK_STAGE,
        "status": "ok",
        "started_at": started_wall.astimezone(timezone.utc).isoformat(),
        "duration_s": round(time.perf_counter() - started, 3),
        "collection_name": collection,
        "config_hash": digest,
        "chunker": str(index_run.get("chunker") or ""),
        "index_run_id": index_run.get("run_id"),
        "embedder_model": index_run.get("embedder_model"),
        "sparse_model": index_run.get("sparse_model"),
        "sparse_revision": index_run.get("sparse_revision"),
        "sparse_device": index_run.get("sparse_device"),
        "scope": {
            "session_id": filters.session_id,
            "tenant_id": filters.tenant_id,
            "space_id": filters.space_id,
        },
        "top_k": int(top_k),
        "prefetch": int(prefetch),
        "candidates": [int(value) for value in candidates_tuple],
        "repeats_requested": int(repeats),
        "repeats_used": int(repeats_used),
        "budget_guard": budget_guard,
        "questions": [query.question_id for query in questions],
        "question_strata": _strata(questions),
        "warmup": rerank_section["warmup"],
        "reranker": rerank_section["reranker"],
        "table": summary["table"],
        "by_candidate": summary["by_candidate"],
        "records": [item.to_row() for item in records],
        "failures": failures,
        "peak_rss_mb": round(float(peak_rss_mb()), 3),
        "versions": versions(),
        "rerank": rerank_section,
    }
    write_json(out_dir / "rerank.json", payload)
    _write_csv(out_dir / "rerank.csv", summary["table"])
    # ``run.json`` без ``records`` (детали — в ``rerank.json``) и без
    # top-level ``session_id``: иначе ``_find_index_run`` принял бы прогон
    # за индексацию.
    run_payload = {key: value for key, value in payload.items() if key != "records"}
    write_json(out_dir / "run.json", run_payload)

    return RerankRun(
        run_id=effective_run_id,
        out_dir=out_dir,
        run=payload,
        table=tuple(summary["table"]),
        records=tuple(records),
        status="ok",
    )
