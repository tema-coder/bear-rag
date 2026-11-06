"""Сводка «до/после» реранка MILCO (E7-T5).

Источник чисел — **готовые артефакты прогонов**, без перезапуска:

* метрики срезов (``ndcg``/``recall``/``mrr``/``precision``) читаются из
  ``rerank_cutoffs.csv`` (пишет ``python -m eval.cli rerank-metrics``);
* латентность ``p50/p95``, ``budget_guard``, ``repeats_used`` и peak RSS —
  из ``run.json`` (агрегат по всем повторам; усреднять перцентили из
  ``rerank.csv`` некорректно).

Дельты считаются к первой конфигурации списка (baseline, Qwen+opensearch) по
той же паре ``(candidate, k)``. Модуль ничего не мутирует: входные
``Mapping``/последовательности только читаются, результат — новые ``dict``.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalDataError
from eval.io.jsonl import read_json

__all__ = [
    "CSV_NAME",
    "JSON_NAME",
    "RERANK_KS",
    "RerankSpec",
    "build_rerank_comparison",
    "comparison_csv",
    "comparison_json",
    "write_rerank_comparison",
]

#: Срезы реранкера (E6-T2): канон 10 → 5 → 3.
RERANK_KS: Final[tuple[int, ...]] = (10, 5, 3)

#: Имена артефактов сводки.
CSV_NAME: Final[str] = "rerank_milco_comparison.csv"
JSON_NAME: Final[str] = "rerank_milco_comparison.json"

#: Колонки ``rerank_cutoffs.csv``, которые читает сводка.
_CUTOFF_COLUMNS: Final[tuple[str, ...]] = (
    "candidate",
    "k",
    "repeat",
    "questions",
    "ndcg",
    "recall",
    "mrr",
    "precision",
)

#: Колонки сводного CSV (стабильный порядок).
_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "configuration",
    "run_id",
    "mode",
    "candidate",
    "k",
    "ndcg",
    "recall",
    "mrr",
    "precision",
    "delta_ndcg",
    "delta_recall",
    "rerank_p50_ms",
    "rerank_p95_ms",
    "total_p50_ms",
    "total_p95_ms",
    "repeats_used",
    "budget_guard_triggered",
    "peak_rss_mb",
    "questions",
)


@dataclass(frozen=True, slots=True)
class RerankSpec:
    """Конфигурация сводки: метка, прогон и режим (``baseline``/``hybrid``)."""

    label: str
    run_id: str
    mode: str = "hybrid"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _read_cutoffs(path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """``(candidate, k)`` → средние по повторам метрики и число вопросов."""
    if not path.is_file():
        raise EvalDataError(f"missing rerank cutoffs artifact: {path}")
    grouped: dict[tuple[int, int], list[dict[str, float]]] = {}
    questions: dict[tuple[int, int], int] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(_CUTOFF_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise EvalDataError(
                f"{path} is missing columns: {sorted(missing)}"
            )
        for row in reader:
            key = (int(row["candidate"]), int(row["k"]))
            grouped.setdefault(key, []).append(
                {
                    name: float(row[name])
                    for name in ("ndcg", "recall", "mrr", "precision")
                }
            )
            questions[key] = int(row["questions"])
    if not grouped:
        raise EvalDataError(f"{path} has no cutoff rows")
    return {
        key: {
            **{
                name: _mean([item[name] for item in rows])
                for name in ("ndcg", "recall", "mrr", "precision")
            },
            "questions": questions[key],
            "repeats": len(rows),
        }
        for key, rows in grouped.items()
    }


def _read_latency(path: Path) -> dict[int, Mapping[str, Any]]:
    """``candidate`` → агрегат ``by_candidate`` из ``run.json``."""
    if not path.is_file():
        raise EvalDataError(f"missing run artifact: {path}")
    run = read_json(path)
    if not isinstance(run, Mapping):
        raise EvalDataError(f"{path} must contain an object")
    by_candidate = run.get("by_candidate")
    if not isinstance(by_candidate, Sequence) or isinstance(
        by_candidate, (str, bytes)
    ):
        raise EvalDataError(f"{path} has no by_candidate list")
    latency: dict[int, Mapping[str, Any]] = {}
    for row in by_candidate:
        if not isinstance(row, Mapping):
            raise EvalDataError(f"{path} by_candidate row must be an object")
        latency[int(row["candidate"])] = row
    return {
        "latency": latency,
        "repeats_used": int(run.get("repeats_used") or 0),
        "budget_guard": run.get("budget_guard") or {},
        "peak_rss_mb": run.get("peak_rss_mb"),
    }


def _config_rows(
    spec: RerankSpec,
    results_dir: Path,
    ks: Sequence[int],
) -> list[dict[str, Any]]:
    run_dir = Path(results_dir) / spec.run_id
    cutoffs = _read_cutoffs(run_dir / "rerank_cutoffs.csv")
    meta = _read_latency(run_dir / "run.json")
    latency = meta["latency"]
    candidates = sorted({candidate for candidate, _ in cutoffs})
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        point = latency.get(candidate)
        if point is None:
            raise EvalDataError(
                f"run {spec.run_id} has no by_candidate for c={candidate}"
            )
        for k in ks:
            values = cutoffs.get((candidate, k))
            if values is None:
                raise EvalDataError(
                    f"run {spec.run_id} has no cutoffs for c={candidate} k={k}"
                )
            rows.append(
                {
                    "configuration": spec.label,
                    "run_id": spec.run_id,
                    "mode": spec.mode,
                    "candidate": candidate,
                    "k": int(k),
                    "ndcg": round(float(values["ndcg"]), 6),
                    "recall": round(float(values["recall"]), 6),
                    "mrr": round(float(values["mrr"]), 6),
                    "precision": round(float(values["precision"]), 6),
                    "rerank_p50_ms": round(
                        float(point.get("rerank_p50_ms") or 0.0), 3
                    ),
                    "rerank_p95_ms": round(
                        float(point.get("rerank_p95_ms") or 0.0), 3
                    ),
                    "total_p50_ms": round(
                        float(point.get("total_p50_ms") or 0.0), 3
                    ),
                    "total_p95_ms": round(
                        float(point.get("total_p95_ms") or 0.0), 3
                    ),
                    "repeats_used": meta["repeats_used"],
                    "budget_guard_triggered": bool(
                        meta["budget_guard"].get("triggered")
                    ),
                    "peak_rss_mb": meta["peak_rss_mb"],
                    "questions": int(values["questions"]),
                }
            )
    return rows


def build_rerank_comparison(
    specs: Sequence[RerankSpec],
    results_dir: Path,
    *,
    ks: Sequence[int] = RERANK_KS,
) -> dict[str, Any]:
    """Строит таблицу «до/после»: конфигурации × кандидат × срез ``k``.

    Args:
        specs: конфигурации; **первая** — baseline для дельт.
        results_dir: корень ``eval/results``.
        ks: срезы (по умолчанию ``10/5/3``).

    Returns:
        Новый словарь ``{"ks", "baseline", "rows"}``; строки сортированы по
        порядку конфигураций, кандидату и ``k`` (10 → 5 → 3).

    Raises:
        EvalConfigError: пустой список конфигураций или ``ks``.
        EvalDataError: нет артефактов/пар ``(candidate, k)``.
    """
    from eval.errors import EvalConfigError

    if not specs:
        raise EvalConfigError("specs must not be empty")
    cutoff_ks = tuple(int(k) for k in ks)
    if not cutoff_ks or any(k <= 0 for k in cutoff_ks):
        raise EvalConfigError(f"ks must be positive ints; got {ks!r}")

    per_config = [_config_rows(spec, Path(results_dir), cutoff_ks) for spec in specs]
    common = {
        int(row["candidate"]) for row in per_config[0]
    }
    for config_rows in per_config[1:]:
        common &= {int(row["candidate"]) for row in config_rows}
    if not common:
        raise EvalDataError("configurations have no common candidates")
    per_config = [
        [row for row in config_rows if int(row["candidate"]) in common]
        for config_rows in per_config
    ]
    baseline_key = {
        (row["candidate"], row["k"]): row for row in per_config[0]
    }
    rows: list[dict[str, Any]] = []
    for config_rows in per_config:
        for row in config_rows:
            base = baseline_key.get((row["candidate"], row["k"]))
            if base is None:
                raise EvalDataError(
                    "baseline has no point c="
                    f"{row['candidate']} k={row['k']}"
                )
            rows.append(
                {
                    **row,
                    "delta_ndcg": round(row["ndcg"] - base["ndcg"], 6),
                    "delta_recall": round(row["recall"] - base["recall"], 6),
                }
            )
    return {
        "source": "rerank_cutoffs.csv + run.json",
        "ks": list(cutoff_ks),
        "candidates": sorted(common),
        "baseline": {"label": specs[0].label, "run_id": specs[0].run_id},
        "rows": rows,
    }


def comparison_csv(payload: Mapping[str, Any]) -> str:
    """CSV сводки (шапка + строки в порядке :data:`_CSV_COLUMNS`)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_CSV_COLUMNS)
    for row in payload.get("rows") or ():
        writer.writerow([row.get(column, "") for column in _CSV_COLUMNS])
    return buffer.getvalue()


def comparison_json(payload: Mapping[str, Any]) -> str:
    """JSON сводки: стабильный порядок ключей и UTF-8 без escaping."""
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def write_rerank_comparison(
    payload: Mapping[str, Any], out_dir: Path
) -> tuple[Path, Path]:
    """Пишет ``rerank_milco_comparison.csv``/``.json``; возвращает пути."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / CSV_NAME
    json_path = target / JSON_NAME
    csv_path.write_text(comparison_csv(payload), encoding="utf-8", newline="\n")
    json_path.write_text(comparison_json(payload), encoding="utf-8", newline="\n")
    return csv_path, json_path
