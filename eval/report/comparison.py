"""Сводная матрица MILCO (E7-T3): конфигурации × метрики × латентность.

Источник истины — ``per_query.jsonl`` прогона: метрики пересчитываются теми же
функциями, что и харнесс (:func:`eval.metrics.evaluate_retrieval`,
:func:`eval.metrics.evaluate_parent`), поэтому срезы ``@20`` (nDCG/MRR) доступны
независимо от того, какие ``k`` попали в ``run.json``. ``run.json`` читается
только для метаданных (``run_id``, коллекция, ``not_prod_path``).

Модуль ничего не мутирует: входные ``Mapping``/последовательности только
читаются, результат — новые ``dict``/``tuple`` (AGENTS.md п.7).
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl
from eval.metrics import (
    CorpusIndex,
    GoldQuestion,
    Hit,
    evaluate_parent,
    evaluate_retrieval,
)

__all__ = [
    "CONFIG_CSV_NAME",
    "CONFIG_JSON_NAME",
    "ConfigSpec",
    "LATENCY_FIELDS",
    "METRIC_KEYS",
    "build_comparison",
    "build_config_row",
    "comparison_csv",
    "comparison_json",
    "latency_from_rows",
    "metrics_from_rows",
    "write_comparison",
]

#: Срезы метрик матрицы (ТЗ E7-T3: R@1/5/10/20, nDCG@5/10/20, MRR@10/20).
RETRIEVAL_KS: Final[tuple[int, ...]] = (1, 5, 10, 20)
NDCG_KS: Final[tuple[int, ...]] = (5, 10, 20)
MRR_KS: Final[tuple[int, ...]] = (10, 20)
PARENT_KS: Final[tuple[int, ...]] = (10, 20)

#: Порядок колонок метрик в сводке (стабилен для CSV/JSON).
METRIC_KEYS: Final[tuple[str, ...]] = (
    "recall@1",
    "recall@5",
    "recall@10",
    "recall@20",
    "ndcg@5",
    "ndcg@10",
    "ndcg@20",
    "mrr@10",
    "mrr@20",
    "precision@5",
    "precision@10",
    "precision@20",
    "parent_recall@10",
    "parent_recall@20",
    "answer_containment@10",
    "answer_containment@20",
)

#: Компоненты латентности запроса (мс) из ``per_query.jsonl``.
LATENCY_FIELDS: Final[tuple[str, ...]] = (
    "embedding_ms",
    "sparse_ms",
    "search_ms",
    "total_ms",
)

#: Имена файлов сводки внутри каталога результатов.
CONFIG_CSV_NAME: Final[str] = "milco_comparison.csv"
CONFIG_JSON_NAME: Final[str] = "milco_comparison.json"

#: Явная формулировка критерия победителей (T3 → T4/T5).
WINNER_CRITERION: Final[str] = (
    "max nDCG@10; tie-break: recall@10 desc, total p95 asc; "
    "hybrid — среди mode=hybrid, sparse-only — среди mode=sparse_only"
)


@dataclass(frozen=True, slots=True)
class ConfigSpec:
    """Строка матрицы: номер, подпись, режим и каталог прогона."""

    config: str
    label: str
    mode: str
    run_id: str


def _percentile(values: Sequence[float], percentile: int) -> float:
    """Nearest-rank перцентиль (та же формула, что в харнессе E3)."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    rank = math.ceil(percentile / 100.0 * len(ordered))
    return ordered[max(0, min(len(ordered), rank) - 1)]


def _hit(row: Mapping[str, Any], rank: int) -> Hit:
    """Хит ``per_query.jsonl`` → :class:`Hit` (rank берётся из строки)."""
    document_id = row.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise EvalDataError("per_query hit is missing document_id")
    raw_rank = row.get("rank")
    position = int(raw_rank) if isinstance(raw_rank, int) and not isinstance(
        raw_rank, bool
    ) else rank
    return Hit(
        chunk_id=str(row.get("chunk_id") or ""),
        document_id=document_id,
        parent_id=row.get("parent_id"),
        rank=position,
    )


def _selected_rows(
    rows: Sequence[Mapping[str, Any]], mode: str
) -> tuple[Mapping[str, Any], ...]:
    """Строки одного режима; пустой режим — ошибка артефакта."""
    selected = tuple(
        row for row in rows if str(row.get("mode") or "") == mode
    )
    if not selected:
        raise EvalDataError(f"per_query.jsonl has no rows for mode {mode!r}")
    return selected


def metrics_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    corpus_index: CorpusIndex,
) -> dict[str, float]:
    """Пересчитывает метрики матрицы из строк ``per_query.jsonl``.

    Args:
        rows: строки журнала запросов (все режимы).
        mode: какой режим брать (``hybrid``/``dense_only``/``sparse_only``).
        corpus_index: снимок корпуса для ``N_rel`` в nDCG и текстов родителей.

    Returns:
        Плоский ``dict`` только из :data:`METRIC_KEYS`, округлённый до 6 знаков.

    Raises:
        EvalDataError: нет строк режима или у вопроса нет ``parent_ids``.
    """
    selected = _selected_rows(rows, mode)
    questions: list[GoldQuestion] = []
    hits_by_question: dict[str, tuple[Hit, ...]] = {}
    for row in selected:
        question_id = str(row.get("question_id") or "")
        document_id = str(row.get("document_id") or "")
        parent_ids = row.get("parent_ids")
        if not isinstance(parent_ids, Sequence) or isinstance(
            parent_ids, (str, bytes)
        ):
            raise EvalDataError(
                f"question {question_id!r}: parent_ids must be a sequence"
            )
        questions.append(
            GoldQuestion(
                question_id=question_id,
                document_id=document_id,
                parent_ids=tuple(parent_ids),
                answer_span=str(row.get("answer_span") or ""),
            )
        )
        raw_hits = row.get("hits")
        hits = raw_hits if isinstance(raw_hits, Sequence) else ()
        hits_by_question[question_id] = tuple(
            _hit(hit, rank)
            for rank, hit in enumerate(hits, start=1)
            if isinstance(hit, Mapping)
        )

    retrieval = evaluate_retrieval(
        questions,
        hits_by_question,
        corpus_index,
        ks=RETRIEVAL_KS,
        ndcg_ks=NDCG_KS,
        mrr_ks=MRR_KS,
    )
    parent = evaluate_parent(
        questions,
        hits_by_question,
        corpus_index,
        {},
        ks=PARENT_KS,
    )
    flat = {**retrieval.flat(), **parent.flat()}
    return {
        key: round(float(flat[key]), 6)
        for key in METRIC_KEYS
        if key in flat
    }


def latency_from_rows(
    rows: Sequence[Mapping[str, Any]], *, mode: str
) -> dict[str, float]:
    """p50/p95 по компонентам запроса из ``per_query.jsonl`` (успешные).

    Ключи: ``<component>_p50_ms``/``<component>_p95_ms`` для
    :data:`LATENCY_FIELDS` плюс ``samples``.
    """
    selected = [
        row
        for row in _selected_rows(rows, mode)
        if row.get("error") is None
    ]
    result: dict[str, float] = {"samples": float(len(selected))}
    for field in LATENCY_FIELDS:
        values = [
            float((row.get("timings") or {}).get(field, 0.0))
            for row in selected
        ]
        name = field.removesuffix("_ms")
        result[f"{name}_p50_ms"] = round(_percentile(values, 50), 3)
        result[f"{name}_p95_ms"] = round(_percentile(values, 95), 3)
    return result


def build_config_row(
    spec: ConfigSpec,
    *,
    results_dir: Path,
    corpus_index: CorpusIndex,
) -> dict[str, Any]:
    """Одна строка матрицы: метаданные прогона + метрики + латентность."""
    run_dir = Path(results_dir) / spec.run_id
    run = read_json(run_dir / "run.json")
    if not isinstance(run, Mapping):
        raise EvalDataError(f"run.json {spec.run_id!r} is not an object")
    rows = read_jsonl(run_dir / "per_query.jsonl")
    return {
        "config": spec.config,
        "label": spec.label,
        "mode": spec.mode,
        "run_id": spec.run_id,
        "chunker": run.get("chunker"),
        "collection": run.get("collection_name"),
        "not_prod_path": run.get("not_prod_path") is True,
        "metrics": metrics_from_rows(
            rows, mode=spec.mode, corpus_index=corpus_index
        ),
        "latency_ms": latency_from_rows(rows, mode=spec.mode),
    }


def _config_key(value: str) -> tuple[int, str]:
    """Стабильная сортировка номеров конфигураций (``1``…``10``)."""
    try:
        return (int(value), value)
    except (TypeError, ValueError):
        return (10**9, str(value))


def _winner(rows: Sequence[Mapping[str, Any]], mode: str) -> dict[str, Any] | None:
    """Победитель среди строк режима по :data:`WINNER_CRITERION`."""
    candidates = [row for row in rows if row["mode"] == mode]
    if not candidates:
        return None
    best = max(
        candidates,
        key=lambda row: (
            row["metrics"].get("ndcg@10", 0.0),
            row["metrics"].get("recall@10", 0.0),
            -row["latency_ms"].get("total_p95_ms", 0.0),
        ),
    )
    return {
        "config": best["config"],
        "label": best["label"],
        "run_id": best["run_id"],
        "mode": best["mode"],
        "ndcg@10": best["metrics"].get("ndcg@10"),
        "recall@10": best["metrics"].get("recall@10"),
        "total_p50_ms": best["latency_ms"].get("total_p50_ms"),
        "total_p95_ms": best["latency_ms"].get("total_p95_ms"),
    }


def build_comparison(
    specs: Sequence[ConfigSpec],
    *,
    results_dir: Path,
    corpus_index: CorpusIndex,
    chunker: str,
) -> dict[str, Any]:
    """Собирает детерминированную сводку по списку конфигураций.

    Порядок строк — по номеру конфигурации, ключи метрик — по
    :data:`METRIC_KEYS`; повторный вызов на тех же артефактах даёт идентичный
    результат.
    """
    ordered = sorted(specs, key=lambda spec: _config_key(spec.config))
    rows = tuple(
        build_config_row(
            spec, results_dir=Path(results_dir), corpus_index=corpus_index
        )
        for spec in ordered
    )
    return {
        "chunker": chunker,
        "queries": int(rows[0]["latency_ms"]["samples"]) if rows else 0,
        "metric_keys": list(METRIC_KEYS),
        "winner_criterion": WINNER_CRITERION,
        "configs": list(rows),
        "winners": {
            "hybrid": _winner(rows, "hybrid"),
            "sparse_only": _winner(rows, "sparse_only"),
        },
    }


def _csv_columns() -> tuple[str, ...]:
    """Заголовок wide-CSV: метаданные + метрики + латентность."""
    latency = tuple(
        f"{field.removesuffix('_ms')}_{kind}_ms"
        for field in LATENCY_FIELDS
        for kind in ("p50", "p95")
    )
    return (
        "config",
        "label",
        "mode",
        "run_id",
        "chunker",
        "collection",
        "not_prod_path",
        *METRIC_KEYS,
        *latency,
    )


def comparison_csv(payload: Mapping[str, Any]) -> str:
    """Wide-CSV: одна строка на конфигурацию, 6 строк в матрице."""
    columns = _csv_columns()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in payload.get("configs", ()):
        latency = row.get("latency_ms") or {}
        metrics = row.get("metrics") or {}
        writer.writerow(
            [
                row.get("config"),
                row.get("label"),
                row.get("mode"),
                row.get("run_id"),
                row.get("chunker"),
                row.get("collection"),
                str(bool(row.get("not_prod_path"))).lower(),
                *[metrics.get(key, "") for key in METRIC_KEYS],
                *[
                    latency.get(f"{field.removesuffix('_ms')}_{kind}_ms", "")
                    for field in LATENCY_FIELDS
                    for kind in ("p50", "p95")
                ],
            ]
        )
    return buffer.getvalue()


def comparison_json(payload: Mapping[str, Any]) -> str:
    """Канонический JSON сводки (сортированные ключи, UTF-8, перевод строки)."""
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def write_comparison(payload: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Пишет ``milco_comparison.csv`` и ``milco_comparison.json``."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / CONFIG_CSV_NAME
    json_path = target / CONFIG_JSON_NAME
    csv_path.write_text(comparison_csv(payload), encoding="utf-8", newline="\n")
    json_path.write_text(comparison_json(payload), encoding="utf-8", newline="\n")
    return csv_path, json_path
