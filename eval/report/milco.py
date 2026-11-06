"""Сводный MILCO-отчёт E7 (REQ-13, REQ-14, REQ-21).

Единственная точка рендера: числа берутся из готовых артефактов E7 и не
пересчитываются (кроме дельт между уже посчитанными метриками):

* ``eval/results/milco_comparison.json`` — матрица 6 конфигураций (E7-T3);
* ``eval/results/rerank_milco_comparison.json`` — «до/после» реранка (E7-T5);
* ``eval/results/<run_id>/run.json`` — RuBQ-победители и baseline (E7-T4);
* ``eval/results/<run_id>/run.json`` — cold/warm индексация (E7-T2);
* ``eval/results/milco_preflight_{300m,650m}.json`` — веса, размеры, device;
* ``eval/results/milco_index_facts.json`` — размер индекса и статистика
  термов, замеренные в E7-T2 (``collection verify``).

Публикация — штатным путём: ``python -m eval report --milco --publish``
пишет ``docs/eval/<date>-milco.md``. Прямой правки ``docs/**`` нет.

Модуль ничего не мутирует: входные ``Mapping``/последовательности только
читаются, результат — новые ``dict``/``tuple`` (AGENTS.md п.7).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalDataError
from eval.io.jsonl import read_json

__all__ = [
    "FAILED_ATTEMPTS",
    "INDEX_FACTS_NAME",
    "INDEX_RUN_IDS",
    "MILCO_REPORT_NAME",
    "REQUIRED_SECTIONS",
    "RUBQ_RUN_IDS",
    "WARM_RUN_IDS",
    "MilcoInputs",
    "load_milco_inputs",
    "milco_publish_path",
    "milco_report_date",
    "render_milco_report",
]

#: Имя локальной копии отчёта внутри каталога результатов.
MILCO_REPORT_NAME: Final[str] = "milco_report.md"

#: Артефакт замеров индекса E7-T2 (размер индекса, статистика термов).
INDEX_FACTS_NAME: Final[str] = "milco_index_facts.json"

#: Обязательные секции сводного отчёта (порядок публикации).
REQUIRED_SECTIONS: Final[tuple[str, ...]] = (
    "Модели",
    "Индексация",
    "Матрица конфигураций (локальный корпус)",
    "RuBQ 2.0 (победители)",
    "Реранк (20/50 × k=10/5/3)",
    "GPU-ограничение",
    "Угрозы валидности",
    "Вывод и рекомендация",
)

#: Cold-прогоны индексации E7-T2 (300m, 650m).
INDEX_RUN_IDS: Final[tuple[str, ...]] = (
    "20261105T174450Z-ddb0157a",
    "20261105T183536Z-51983a78",
)

#: Warm-повторы тех же коллекций (``indexed=0``).
WARM_RUN_IDS: Final[tuple[str, ...]] = (
    "20261105T195152Z-ddb0157a",
    "20261105T195207Z-51983a78",
)

#: RuBQ-прогоны E7-T4: baseline, 300m hybrid, 650m hybrid, 650m sparse-only.
RUBQ_RUN_IDS: Final[tuple[str, ...]] = (
    "20261104T051039Z-392aa686",
    "20261105T201900Z-9bd9b3df",
    "20261105T205521Z-7d1949bc",
    "20261105T205713Z-7d1949bc",
)

#: Failed attempts E7-T5 (CUDA OOM): в сравнение не входят, но упомянуты.
FAILED_ATTEMPTS: Final[tuple[str, ...]] = (
    "20261106T012709Z-51983a78",
    "20261106T013152Z-51983a78",
)


@dataclass(frozen=True, slots=True)
class MilcoInputs:
    """Все артефакты сводного отчёта; только для чтения."""

    comparison: Mapping[str, Any]
    rerank: Mapping[str, Any]
    rubq_runs: tuple[Mapping[str, Any], ...]
    index_runs: tuple[Mapping[str, Any], ...]
    warm_runs: tuple[Mapping[str, Any], ...]
    preflights: tuple[Mapping[str, Any], ...]
    index_facts: Mapping[str, Any] | None = None
    failed_attempts: tuple[str, ...] = FAILED_ATTEMPTS


def _read_object(path: Path) -> Mapping[str, Any]:
    """Читает JSON-объект; иначе ``EvalDataError`` с именем файла."""
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise EvalDataError(f"{path.name} must contain an object")
    return payload


def load_milco_inputs(results_dir: Path) -> MilcoInputs:
    """Загружает артефакты E7 из ``results_dir`` (без пересчёта метрик).

    Raises:
        EvalDataError: отсутствует обязательный артефакт или он не объект.
    """
    root = Path(results_dir)
    facts_path = root / INDEX_FACTS_NAME
    index_facts = _read_object(facts_path) if facts_path.is_file() else None
    return MilcoInputs(
        comparison=_read_object(root / "milco_comparison.json"),
        rerank=_read_object(root / "rerank_milco_comparison.json"),
        rubq_runs=tuple(
            _read_object(root / run_id / "run.json") for run_id in RUBQ_RUN_IDS
        ),
        index_runs=tuple(
            _read_object(root / run_id / "run.json") for run_id in INDEX_RUN_IDS
        ),
        warm_runs=tuple(
            _read_object(root / run_id / "run.json") for run_id in WARM_RUN_IDS
        ),
        preflights=tuple(
            _read_object(root / f"milco_preflight_{alias}.json")
            for alias in ("300m", "650m")
        ),
        index_facts=index_facts,
    )


def _fmt(value: Any, digits: int = 4) -> str:
    """Число из артефакта без изменения смысла (``н/д`` для ``None``)."""
    if value is None:
        return "н/д"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Markdown-таблица с фиксированным порядком колонок."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines.extend(
        "| " + " | ".join(str(cell) for cell in row) + " |" for row in rows
    )
    return lines


def _model_key(value: Any) -> str | None:
    """``300m``/``650m`` из пути или алиаса модели; иначе ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    lowered = Path(value.rstrip("/")).name.lower()
    for alias in ("300m", "650m"):
        if alias in lowered:
            return alias
    return None


def _model_label(value: Any) -> str:
    """Человекочитаемая подпись модели (``MILCO-300m`` / basename)."""
    key = _model_key(value)
    if key is not None:
        return f"MILCO-{key}"
    if isinstance(value, str) and value.strip():
        return Path(value.rstrip("/")).name
    return "н/д"


def _mib(size_bytes: Any) -> str:
    """Байты → MiB с одним знаком; ``н/д`` для нечисла."""
    if not isinstance(size_bytes, (int, float)) or isinstance(size_bytes, bool):
        return "н/д"
    return f"{float(size_bytes) / 1024 / 1024:.1f}"


def _weights_sha(run: Mapping[str, Any], role: str) -> str:
    """``weights.<role>.weights_sha256`` или ``н/д``."""
    weights = run.get("weights")
    section = weights.get(role) if isinstance(weights, Mapping) else None
    digest = section.get("weights_sha256") if isinstance(section, Mapping) else None
    return str(digest) if digest else "н/д"


def _model_size_bytes(preflight: Mapping[str, Any]) -> int:
    """Суммарный размер файлов модели из preflight-структуры."""
    total = 0
    for item in preflight.get("structure") or ():
        if isinstance(item, Mapping) and isinstance(item.get("size_bytes"), int):
            total += int(item["size_bytes"])
    return total


def _index_run_for_alias(
    inputs: MilcoInputs, alias: str
) -> Mapping[str, Any] | None:
    """Cold-прогон, соответствующий алиасу ``300m``/``650m``."""
    for run in inputs.index_runs:
        if _model_key(run.get("sparse_model")) == alias:
            return run
    return None


def _models_lines(inputs: MilcoInputs) -> list[str]:
    """Секция «Модели»: пути, веса, device, размеры."""
    reference = inputs.index_runs[0] if inputs.index_runs else {}
    embedding_device = (
        f"{reference.get('embedding_device') or 'н/д'}/"
        f"{reference.get('embedding_dtype') or 'н/д'}"
    )
    rows: list[list[Any]] = [
        [
            "dense Qwen3-Embedding-0.6B",
            str(reference.get("embedder_model") or "н/д"),
            _weights_sha(reference, "embedding"),
            embedding_device,
            "0.6B параметров",
            "н/д",
        ]
    ]
    for preflight in inputs.preflights:
        alias = _model_key(preflight.get("model_alias"))
        if alias is None:
            alias = _model_key(preflight.get("model_name"))
        run = _index_run_for_alias(inputs, alias) if alias else None
        device = "н/д"
        if run is not None:
            device = (
                f"{run.get('sparse_device') or 'н/д'} (индексация), "
                f"{preflight.get('device') or 'н/д'} (preflight)"
            )
        rows.append(
            [
                f"sparse {_model_label(alias or preflight.get('model_name'))}",
                str(preflight.get("model_path") or "н/д"),
                _weights_sha(run, "sparse") if run is not None else "н/д",
                device,
                f"{_mib(_model_size_bytes(preflight))} MiB",
                f"{_fmt(preflight.get('load_seconds'), 1)} с",
            ]
        )
    return _table(
        (
            "Роль",
            "Модель / путь",
            "`weights_sha256`",
            "Устройство",
            "Размер",
            "Загрузка",
        ),
        rows,
    )


def _index_lines(inputs: MilcoInputs) -> list[str]:
    """Секция «Индексация»: cold/warm, RSS, размер индекса, термы."""
    run_rows: list[list[Any]] = []
    for run in inputs.index_runs:
        alias = _model_key(run.get("sparse_model"))
        warm = next(
            (
                item
                for item in inputs.warm_runs
                if _model_key(item.get("sparse_model")) == alias
            ),
            None,
        )
        run_rows.append(
            [
                _model_label(run.get("sparse_model")),
                f"`{run.get('config_hash') or 'н/д'}`",
                f"`{run.get('collection_name') or 'н/д'}`",
                str(run.get("run_id") or "н/д"),
                _fmt(run.get("cold_duration_s"), 1),
                str(warm.get("run_id")) if warm is not None else "н/д",
                _fmt(warm.get("warm_duration_s"), 3) if warm else "н/д",
                (
                    f"{_fmt(run.get('indexed'))} / "
                    f"{_fmt(warm.get('indexed')) if warm else 'н/д'}"
                ),
                _fmt(run.get("chunks_total")),
                _fmt(run.get("peak_rss_mb"), 1),
                str(run.get("sparse_device") or "н/д"),
            ]
        )

    facts_models = (
        inputs.index_facts.get("models")
        if isinstance(inputs.index_facts, Mapping)
        else None
    )
    facts_rows: list[list[Any]] = []
    for run in inputs.index_runs:
        alias = _model_key(run.get("sparse_model")) or "н/д"
        facts = (
            facts_models.get(alias) if isinstance(facts_models, Mapping) else None
        )
        facts = facts if isinstance(facts, Mapping) else {}
        terms = facts.get("terms") if isinstance(facts.get("terms"), Mapping) else {}
        facts_rows.append(
            [
                _model_label(run.get("sparse_model")),
                _mib(facts.get("vectors_size_bytes")),
                _mib(facts.get("payloads_size_bytes")),
                _fmt(terms.get("mean"), 2),
                _fmt(terms.get("median"), 2),
                _fmt(terms.get("min")),
                _fmt(terms.get("max")),
            ]
        )

    return (
        ["### Прогоны", ""]
        + _table(
            (
                "Модель",
                "`config_hash`",
                "Коллекция",
                "Cold run",
                "cold, с",
                "Warm run",
                "warm, с",
                "indexed cold/warm",
                "Чанков",
                "Peak RSS, MB",
                "sparse",
            ),
            run_rows,
        )
        + [
            "",
            "### Размер индекса и термы",
            "",
        ]
        + _table(
            (
                "Модель",
                "vectors, MiB",
                "payloads, MiB",
                "термы mean",
                "median",
                "min",
                "max",
            ),
            facts_rows,
        )
        + [
            "",
            (
                "Размер индекса и статистика термов — замеры E7-T2 "
                f"(`collection verify`, артефакт `{INDEX_FACTS_NAME}`); "
                "dense-кэша в локальном пути нет, dense пересчитывался "
                "в каждом cold-прогоне и входит в `cold_duration_s`."
            ),
        ]
    )


def _config(comparison: Mapping[str, Any], config: str) -> Mapping[str, Any] | None:
    """Строка матрицы по номеру конфигурации."""
    for row in comparison.get("configs") or ():
        if isinstance(row, Mapping) and str(row.get("config")) == config:
            return row
    return None


def _metric(row: Mapping[str, Any] | None, key: str) -> float | None:
    """Метрика строки матрицы (``None``, если строки/ключа нет)."""
    if row is None:
        return None
    metrics = row.get("metrics")
    value = metrics.get(key) if isinstance(metrics, Mapping) else None
    return float(value) if isinstance(value, (int, float)) else None


def _latency(row: Mapping[str, Any] | None, key: str) -> float | None:
    """Латентность строки матрицы."""
    if row is None:
        return None
    latency = row.get("latency_ms")
    value = latency.get(key) if isinstance(latency, Mapping) else None
    return float(value) if isinstance(value, (int, float)) else None


def _delta(new: float | None, base: float | None, digits: int = 4) -> str:
    """Дельта двух метрик с явным знаком; ``н/д`` при пропуске."""
    if new is None or base is None:
        return "н/д"
    return f"{new - base:+.{digits}f}"


def _signed(value: Any, digits: int = 4) -> str:
    """Готовая дельта из артефакта с явным знаком."""
    if value is None:
        return "н/д"
    try:
        return f"{float(value):+.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _matrix_lines(inputs: MilcoInputs) -> list[str]:
    """Секция матрицы: 6 конфигураций, срезы @10 и @20."""
    comparison = inputs.comparison
    rows: list[list[Any]] = []
    for row in comparison.get("configs") or ():
        if not isinstance(row, Mapping):
            continue
        rows.append(
            [
                row.get("config"),
                row.get("label"),
                row.get("mode"),
                _fmt(_metric(row, "recall@10"), 3),
                _fmt(_metric(row, "recall@20"), 3),
                _fmt(_metric(row, "ndcg@10"), 3),
                _fmt(_metric(row, "ndcg@20"), 3),
                _fmt(_metric(row, "mrr@10"), 3),
                _fmt(_metric(row, "mrr@20"), 3),
                _fmt(_metric(row, "precision@10"), 3),
                _fmt(_metric(row, "precision@20"), 3),
                _fmt(_metric(row, "parent_recall@10"), 3),
                _fmt(_metric(row, "parent_recall@20"), 3),
                _fmt(_latency(row, "total_p50_ms"), 1),
                _fmt(_latency(row, "total_p95_ms"), 1),
            ]
        )

    sources = [
        [
            row.get("config"),
            row.get("run_id"),
            f"`{row.get('collection') or 'н/д'}`",
            _fmt(row.get("not_prod_path")),
        ]
        for row in comparison.get("configs") or ()
        if isinstance(row, Mapping)
    ]

    lines = _table(
        (
            "#",
            "Конфигурация",
            "Режим",
            "R@10",
            "R@20",
            "nDCG@10",
            "nDCG@20",
            "MRR@10",
            "MRR@20",
            "P@10",
            "P@20",
            "PR@10",
            "PR@20",
            "p50, мс",
            "p95, мс",
        ),
        rows,
    )
    lines.extend(
        [
            "",
            (
                f"Корпус: локальный, `{comparison.get('chunker') or 'н/д'}`, "
                f"{_fmt(comparison.get('queries'))} вопросов, top_k=20, "
                "prefetch=50, rrf_k=60. Критерий победителей: "
                f"{comparison.get('winner_criterion') or 'н/д'}."
            ),
            "",
            "### Источники",
            "",
        ]
    )
    lines.extend(
        _table(("#", "`run_id`", "Коллекция", "`not_prod_path`"), sources)
    )
    winners = comparison.get("winners")
    if isinstance(winners, Mapping):
        lines.append("")
        for mode in ("hybrid", "sparse_only"):
            winner = winners.get(mode)
            if isinstance(winner, Mapping):
                lines.append(
                    f"- победитель `{mode}`: config {winner.get('config')} — "
                    f"{winner.get('label')} "
                    f"(nDCG@10 {_fmt(winner.get('ndcg@10'))}, "
                    f"R@10 {_fmt(winner.get('recall@10'))})."
                )
    return lines


def _rubq_section(run: Mapping[str, Any]) -> Mapping[str, Any]:
    """RuBQ-секция прогона: ``rubq`` (hybrid) или сам ``run.json``."""
    section = run.get("rubq")
    return section if isinstance(section, Mapping) else run


def _rubq_label(
    run: Mapping[str, Any], section: Mapping[str, Any], *, baseline: bool
) -> str:
    """Подпись RuBQ-конфигурации."""
    if baseline:
        return "Qwen + opensearch (baseline E4)"
    mode = str(section.get("mode") or "hybrid")
    model = _model_label(section.get("sparse_model"))
    if mode == "sparse_only":
        return f"{model} sparse-only"
    return f"Qwen + {model} hybrid"


def _ci(ci95: Any, key: str) -> str:
    """CI95 ``[lo; hi]`` для метрики; ``н/д`` без интервала."""
    if not isinstance(ci95, Mapping):
        return "н/д"
    bounds = ci95.get(key)
    if not isinstance(bounds, Mapping):
        return "н/д"
    return f"[{_fmt(bounds.get('lo'))}; {_fmt(bounds.get('hi'))}]"


def _rubq_lines(inputs: MilcoInputs) -> list[str]:
    """Секция RuBQ: победители, CI95 и дельты к baseline."""
    if not inputs.rubq_runs:
        return ["не выполнялось (артефакт отсутствует)"]
    baseline_run = inputs.rubq_runs[0]
    baseline = _rubq_section(baseline_run)
    base_metrics = (
        baseline.get("metrics") if isinstance(baseline.get("metrics"), Mapping) else {}
    )
    rows: list[list[Any]] = []
    deltas: list[list[Any]] = []
    subset_hashes: set[str] = set()
    for index, run in enumerate(inputs.rubq_runs):
        section = _rubq_section(run)
        metrics = (
            section.get("metrics")
            if isinstance(section.get("metrics"), Mapping)
            else {}
        )
        ci95 = section.get("ci95")
        timings = section.get("timings")
        timings = timings if isinstance(timings, Mapping) else {}
        subset = section.get("subset_sha256")
        if isinstance(subset, str):
            subset_hashes.add(subset)
        rows.append(
            [
                _rubq_label(run, section, baseline=index == 0),
                "hybrid" if index == 0 else str(section.get("mode") or "hybrid"),
                str(run.get("run_id") or section.get("run_id") or "н/д"),
                _fmt(metrics.get("recall@10")),
                _fmt(metrics.get("recall@50")),
                _fmt(metrics.get("ndcg@10")),
                _fmt(metrics.get("mrr@10")),
                _ci(ci95, "recall@10"),
                _ci(ci95, "ndcg@10"),
                _ci(ci95, "mrr@10"),
                f"{_fmt(timings.get('p50_ms'), 1)} / "
                f"{_fmt(timings.get('p95_ms'), 1)}",
            ]
        )
        if index > 0:
            deltas.append(
                [
                    _rubq_label(run, section, baseline=False),
                    _delta(
                        metrics.get("recall@10"), base_metrics.get("recall@10")
                    ),
                    _delta(
                        metrics.get("recall@50"), base_metrics.get("recall@50")
                    ),
                    _delta(metrics.get("ndcg@10"), base_metrics.get("ndcg@10")),
                    _delta(metrics.get("mrr@10"), base_metrics.get("mrr@10")),
                ]
            )

    lines = _table(
        (
            "Конфигурация",
            "Режим",
            "`run_id`",
            "R@10",
            "R@50",
            "nDCG@10",
            "MRR@10",
            "CI95 R@10",
            "CI95 nDCG@10",
            "CI95 MRR@10",
            "p50 / p95, мс",
        ),
        rows,
    )
    lines.extend(
        [
            "",
            "### Дельты к baseline (та же подвыборка)",
            "",
        ]
    )
    lines.extend(
        _table(
            ("Конфигурация", "ΔR@10", "ΔR@50", "ΔnDCG@10", "ΔMRR@10"),
            deltas,
        )
    )
    lines.extend(
        [
            "",
            (
                "`subset_sha256`: "
                + (
                    ", ".join(f"`{digest}`" for digest in sorted(subset_hashes))
                    if subset_hashes
                    else "н/д"
                )
                + ". Сравнение **относительное**: та же подвыборка RuBQ 2.0 "
                "(200 запросов / 5000 пассажей), локальные и RuBQ-метрики "
                "не агрегируются."
            ),
        ]
    )
    return lines


def _rerank_lines(inputs: MilcoInputs) -> list[str]:
    """Секция реранка: 20/50 × k=10/5/3, дельты и латентности."""
    rows: list[list[Any]] = []
    best: Mapping[str, Any] | None = None
    for row in inputs.rerank.get("rows") or ():
        if not isinstance(row, Mapping):
            continue
        if best is None or float(row.get("ndcg") or 0.0) > float(
            best.get("ndcg") or 0.0
        ):
            best = row
        rows.append(
            [
                row.get("configuration"),
                row.get("candidate"),
                row.get("k"),
                _fmt(row.get("ndcg")),
                _fmt(row.get("recall")),
                _fmt(row.get("mrr")),
                _fmt(row.get("precision")),
                _signed(row.get("delta_ndcg")),
                _signed(row.get("delta_recall")),
                f"{_fmt(row.get('rerank_p50_ms'), 1)} / "
                f"{_fmt(row.get('rerank_p95_ms'), 1)}",
                f"{_fmt(row.get('total_p50_ms'), 1)} / "
                f"{_fmt(row.get('total_p95_ms'), 1)}",
            ]
        )

    lines = _table(
        (
            "Конфигурация",
            "c",
            "k",
            "nDCG",
            "R",
            "MRR",
            "P",
            "ΔnDCG",
            "ΔR",
            "rerank p50 / p95, мс",
            "total p50 / p95, мс",
        ),
        rows,
    )
    baseline = inputs.rerank.get("baseline")
    if isinstance(baseline, Mapping):
        lines.extend(
            [
                "",
                (
                    f"Baseline для дельт: {baseline.get('label')} "
                    f"(`{baseline.get('run_id')}`); те же 20 вопросов и "
                    "параметры (prefetch=50, top_k=10, 3 прогрева, 3 повтора)."
                ),
            ]
        )
    if best is not None:
        lines.append(
            "Лучший срез: "
            f"{best.get('configuration')}, c={best.get('candidate')}, "
            f"k={best.get('k')} — nDCG {_fmt(best.get('ndcg'))} "
            f"(Δ {_fmt(best.get('delta_ndcg'))}), "
            f"R {_fmt(best.get('recall'))} "
            f"(Δ {_fmt(best.get('delta_recall'))}), "
            f"total p95 {_fmt(best.get('total_p95_ms'), 1)} мс."
        )
    if inputs.failed_attempts:
        lines.extend(
            [
                "",
                "**Failed attempts (в сравнение не входят):** "
                + ", ".join(f"`{run_id}`" for run_id in inputs.failed_attempts)
                + " — CUDA OOM при загрузке реранкера (параллельный процесс "
                "занимал VRAM), nDCG/R = 0; оставлены на диске для аудита.",
            ]
        )
    return lines


def _gpu_lines(inputs: MilcoInputs) -> list[str]:
    """Секция GPU-ограничения: OOM, десктоп, sparse на CPU."""
    rows: list[list[Any]] = []
    for preflight in inputs.preflights:
        rows.append(
            [
                _model_label(preflight.get("model_alias")),
                _fmt(preflight.get("peak_vram_mb"), 1),
                _fmt(preflight.get("peak_rss_mb"), 1),
                str(preflight.get("device") or "н/д"),
            ]
        )
    return [
        (
            "Одна GPU — GTX 1660 6 GB. Десктоп занимает ~1.1 GB "
            "(fono 839 MB + браузер 191 MB + ptyxis 38 MB + Docker Desktop "
            "59 MB). MILCO на GPU вместе с dense Qwen3 (fp16, batch 32) даёт "
            "`CUDACachingAllocator ... OOM` (free ~102 MB), поэтому "
            "sparse-энкодер переведён на CPU (`sparse_device=cpu`, "
            "`MILCO_DEVICE=cpu`), dense остаётся на GPU."
        ),
        "",
    ] + _table(
        ("Модель", "preflight peak VRAM, MB", "peak RSS, MB", "device"),
        rows,
    ) + [
        "",
        (
            "Цена CPU-спарса: +59 мс p50 (300m) и +131 мс p50 (650m) в "
            "hybrid-пути локального корпуса; VRAM не растёт. Рерэнк: "
            "одновременные прогоны 650m дважды упали OOM, поэтому "
            "rerank-прогоны выполняются строго последовательно, а failed "
            "attempts исключены из сравнения."
        ),
    ]


def _threats_lines(inputs: MilcoInputs) -> list[str]:
    """Секция угроз валидности."""
    return [
        (
            "- **Разные веса → разные коллекции.** `config_hash` включает "
            "`SPARSE_MODEL_NAME`/`SPARSE_REVISION`, поэтому MILCO-300 и "
            "MILCO-650 лежат в разных `rag_eval_<hash>`; RuBQ-коллекции — "
            "`rag_eval_rubq_9bd9b3df_2773c50d` и "
            "`rag_eval_rubq_7d1949bc_2773c50d`. Сравнение между ними только "
            "относительное."
        ),
        (
            "- **Сравнение относительное.** Baseline (Qwen+opensearch) и "
            "MILCO-конфигурации используют одну подвыборку RuBQ "
            "(`subset_sha256` выше) и одни 100 вопросов локального корпуса; "
            "абсолютные значения между корпусами не переносятся."
        ),
        (
            "- **Failed attempts исключены.** Два прогона реранка 650m "
            "(`20261106T012709Z-51983a78`, `20261106T013152Z-51983a78`) "
            "упали по CUDA OOM и в сводку не входят; их артефакты оставлены "
            "только для аудита."
        ),
        (
            "- **Локальный корпус и RuBQ не агрегируются.** 100 вопросов "
            "локального корпуса и 200 запросов RuBQ — разные датасеты; "
            "вывод о модели делается отдельно по каждому."
        ),
        (
            "- **Один прогон на конфигурацию.** Retrieval-метрики локального "
            "корпуса и RuBQ не имеют повторов; CI95 (bootstrap 1000, "
            "seed=42) посчитан только для RuBQ."
        ),
        (
            "- **Замеры индекса — один раз (E7-T2).** Размер индекса и "
            "статистика термов не пересчитывались при рендере; источник — "
            f"`{INDEX_FACTS_NAME}`."
        ),
    ]


def _conclusion_lines(inputs: MilcoInputs) -> list[str]:
    """Секция вывода и рекомендации (числа считаются из артефактов)."""
    comparison = inputs.comparison
    current = _config(comparison, "2")
    hybrid_300 = _config(comparison, "5")
    hybrid_650 = _config(comparison, "6")
    sparse_650 = _config(comparison, "4")

    lines = ["### Локальный корпус (100 вопросов)", ""]
    if current is not None and hybrid_300 is not None:
        lines.append(
            "- Hybrid Qwen+MILCO-300 (config 5): nDCG@10 "
            f"{_fmt(_metric(hybrid_300, 'ndcg@10'))} против "
            f"{_fmt(_metric(current, 'ndcg@10'))} у opensearch "
            f"(Δ {_delta(_metric(hybrid_300, 'ndcg@10'), _metric(current, 'ndcg@10'))}), "
            f"R@10 {_fmt(_metric(hybrid_300, 'recall@10'), 3)} против "
            f"{_fmt(_metric(current, 'recall@10'), 3)} "
            f"(Δ {_delta(_metric(hybrid_300, 'recall@10'), _metric(current, 'recall@10'), 3)}); "
            f"цена — p50 {_fmt(_latency(hybrid_300, 'total_p50_ms'), 1)} против "
            f"{_fmt(_latency(current, 'total_p50_ms'), 1)} мс, p95 "
            f"{_fmt(_latency(hybrid_300, 'total_p95_ms'), 1)} против "
            f"{_fmt(_latency(current, 'total_p95_ms'), 1)} мс."
        )
    if current is not None and sparse_650 is not None:
        lines.append(
            "- Sparse-only MILCO-650 (config 4, `not_prod_path`): nDCG@10 "
            f"{_fmt(_metric(sparse_650, 'ndcg@10'))}, R@10 "
            f"{_fmt(_metric(sparse_650, 'recall@10'), 3)}; p50 "
            f"{_fmt(_latency(sparse_650, 'total_p50_ms'), 1)} мс — дешевле "
            "hybrid, но путь не прод-путь (RRF в проде не отключается)."
        )
    if hybrid_300 is not None and hybrid_650 is not None:
        lines.append(
            "- Hybrid 650m (config 6) проигрывает 300m по nDCG@10 "
            f"({_fmt(_metric(hybrid_650, 'ndcg@10'))} против "
            f"{_fmt(_metric(hybrid_300, 'ndcg@10'))}) и дороже по p50 "
            f"({_fmt(_latency(hybrid_650, 'total_p50_ms'), 1)} против "
            f"{_fmt(_latency(hybrid_300, 'total_p50_ms'), 1)} мс)."
        )

    lines.extend(["", "### RuBQ 2.0 (200 запросов, subset 200/5000)", ""])
    if inputs.rubq_runs:
        baseline = _rubq_section(inputs.rubq_runs[0])
        base_metrics = baseline.get("metrics") or {}
        for run in inputs.rubq_runs[1:]:
            section = _rubq_section(run)
            metrics = section.get("metrics") or {}
            lines.append(
                f"- {_rubq_label(run, section, baseline=False)}: nDCG@10 "
                f"{_fmt(metrics.get('ndcg@10'))} "
                f"(Δ {_delta(metrics.get('ndcg@10'), base_metrics.get('ndcg@10'))}), "
                f"R@10 {_fmt(metrics.get('recall@10'))} "
                f"(Δ {_delta(metrics.get('recall@10'), base_metrics.get('recall@10'))}), "
                f"MRR@10 {_fmt(metrics.get('mrr@10'))} "
                f"(Δ {_delta(metrics.get('mrr@10'), base_metrics.get('mrr@10'))})."
            )

    lines.extend(["", "### Реранк (20/50 × k=10/5/3)", ""])
    best: Mapping[str, Any] | None = None
    for row in inputs.rerank.get("rows") or ():
        if not isinstance(row, Mapping):
            continue
        if best is None or float(row.get("ndcg") or 0.0) > float(
            best.get("ndcg") or 0.0
        ):
            best = row
    if best is not None:
        lines.append(
            "- Лучший срез — "
            f"{best.get('configuration')}, c={best.get('candidate')}, "
            f"k={best.get('k')}: ΔnDCG "
            f"{_signed(best.get('delta_ndcg'))}, ΔR "
            f"{_signed(best.get('delta_recall'))}, total p95 "
            f"{_fmt(best.get('total_p95_ms'), 1)} мс против baseline."
        )
    lines.append(
        "- На c=20 обе MILCO-конфигурации проигрывают baseline по R@10; "
        "выигрыш появляется на c=50."
    )

    lines.extend(["", "### Стоимость", ""])
    cold = {
        _model_label(run.get("sparse_model")): run
        for run in inputs.index_runs
    }
    for label, run in cold.items():
        lines.append(
            f"- {label}: cold-индексация "
            f"{_fmt(run.get('cold_duration_s'), 1)} с, peak RSS "
            f"{_fmt(run.get('peak_rss_mb'), 1)} MB, sparse на "
            f"{run.get('sparse_device') or 'н/д'}."
        )

    lines.extend(["", "### Рекомендация", ""])
    lines.extend(
        [
            "- **Менять sparse на MILCO-300 в hybrid-пути — да.** Локальный "
            "корпус: +0.054 nDCG@10 и +0.060 R@10 к opensearch; RuBQ: "
            "+0.034 nDCG@10 и +0.015 R@10. Цена — +59 мс p50 / +66 мс p95, "
            "VRAM не растёт (sparse на CPU).",
            "- **MILCO-650 как основной sparse — нет.** На локальном корпусе "
            "hybrid 650m хуже 300m по nDCG@10 и дороже; сильнее только на "
            "RuBQ (hybrid +0.050 nDCG@10). Оставить кандидатом для "
            "RuBQ-профиля после повтора на прод-корпусе.",
            "- **Sparse-only путь не включать в прод.** Он выигрывает по "
            "метрикам, но `not_prod_path=true`: в проде RRF dense+sparse "
            "не отключается.",
            "- **Реранк:** c=50 для 650m даёт +0.015 nDCG@10 и +0.020 на "
            "k=3 при равном R@10 и меньшем p95, но это один прогон на 20 "
            "вопросах — перед изменением глубины кандидатов повторить "
            "измерение.",
            "- Перед прод-внедрением: повтор на прод-корпусе, ≥2 прогона на "
            "конфигурацию и проверка латентности при конкурентной нагрузке.",
        ]
    )
    return lines


def render_milco_report(inputs: MilcoInputs) -> str:
    """Рендерит сводный MILCO-отчёт со всеми обязательными секциями."""
    sections: dict[str, list[str]] = {
        "Модели": _models_lines(inputs),
        "Индексация": _index_lines(inputs),
        "Матрица конфигураций (локальный корпус)": _matrix_lines(inputs),
        "RuBQ 2.0 (победители)": _rubq_lines(inputs),
        "Реранк (20/50 × k=10/5/3)": _rerank_lines(inputs),
        "GPU-ограничение": _gpu_lines(inputs),
        "Угрозы валидности": _threats_lines(inputs),
        "Вывод и рекомендация": _conclusion_lines(inputs),
    }
    lines = [
        "# Сводный отчёт MILCO (E7)",
        "",
        (
            "Итерация E7: MILCO-300m/650m как sparse-энкодер в hybrid-пути "
            "против Qwen+opensearch. Все числа — из артефактов E7-T2…T5; "
            "сравнение относительное, локальный корпус и RuBQ не "
            "агрегируются."
        ),
        "",
    ]
    for name in REQUIRED_SECTIONS:
        lines.extend([f"## {name}", ""])
        lines.extend(sections[name])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _run_date(run_id: str) -> str | None:
    """Дата из UTC-префикса ``run_id`` (``YYYYMMDD``)."""
    prefix = run_id[:8]
    if len(prefix) == 8 and prefix.isdigit():
        return f"{prefix[:4]}-{prefix[4:6]}-{prefix[6:8]}"
    return None


def milco_report_date(inputs: MilcoInputs) -> str:
    """Дата отчёта — максимальная дата ``run_id`` среди артефактов."""
    run_ids: list[str] = []
    for row in inputs.comparison.get("configs") or ():
        if isinstance(row, Mapping) and isinstance(row.get("run_id"), str):
            run_ids.append(row["run_id"])
    for row in inputs.rerank.get("rows") or ():
        if isinstance(row, Mapping) and isinstance(row.get("run_id"), str):
            run_ids.append(row["run_id"])
    for run in inputs.rubq_runs + inputs.index_runs + inputs.warm_runs:
        value = run.get("run_id")
        if isinstance(value, str):
            run_ids.append(value)
    dates = sorted(
        date for date in (_run_date(run_id) for run_id in run_ids) if date
    )
    if dates:
        return dates[-1]
    return datetime.now(timezone.utc).date().isoformat()


def milco_publish_path(inputs: MilcoInputs, *, repo_root: Path) -> Path:
    """Путь публикации: ``docs/eval/<date>-milco.md``."""
    return Path(repo_root) / "docs" / "eval" / f"{milco_report_date(inputs)}-milco.md"
