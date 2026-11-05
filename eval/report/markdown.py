"""Markdown-отчёт прогона: обязательные секции REQ-13 + «Воспроизводимость».

Единственная точка форматирования: числа берутся из артефактов прогона
(``run.json``, ``rerank.json``, ``hnsw_ef.json``, ``rubq``-секция) и больше
нигде не пересчитываются. Секции, которых нет в smoke (реранк, RuBQ 2.0,
CI95), печатаются явной пометкой «не выполнялось», а не исчезают.

Режим E4: :func:`render_report` принимает дополнительные артефакты
(``rubq``, ``rerank``, ``ci95``, ``failures``) и рендерит полный отчёт
REQ-13 для публикации в ``docs/eval/``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

__all__ = [
    "NOT_RUN",
    "NOT_RUN_ARTIFACT",
    "REQUIRED_SECTIONS",
    "render_report",
]

#: Текст-заглушка секции, которая в smoke не выполняется.
NOT_RUN: Final[str] = "не выполнялось (smoke)"

#: Текст-заглушка E4-секции, для которой не найден артефакт прогона.
NOT_RUN_ARTIFACT: Final[str] = "не выполнялось (артефакт отсутствует)"

#: Обязательные секции REQ-13 в порядке отчёта.
REQUIRED_SECTIONS: Final[tuple[str, ...]] = (
    "Окружение",
    "Корпус",
    "Конфигурация",
    "Слой 1 — целостность",
    "Аудит эталонов",
    "Слой 2 — retrieval",
    "Абляция `hnsw_ef` (не прод-путь)",
    "Абляция `semantic` (не прод-путь)",
    "Слой 3 — достаточность контекста",
    "Срезы выдачи",
    "Реранк",
    "RuBQ 2.0",
    "CI 95%",
    "MIRACL",
    "Разбивка по форматам",
    "Ошибки",
    "Стоимость",
    "Воспроизводимость",
    "Веса моделей",
    "Угрозы валидности",
)


def _number(value: Any) -> str:
    """Форматирует значение из ``run.json`` без изменения смысла."""
    if value is None:
        return "н/д"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _metrics_table(
    values: Mapping[str, Any], *, skip: tuple[str, ...] = ()
) -> list[str]:
    """Таблица «метрика → значение» по плоскому словарю метрик."""
    lines = ["| Метрика | Значение |", "|---|---|"]
    for key in sorted(values):
        if key in skip:
            continue
        value = values[key]
        if isinstance(value, Mapping):
            continue
        lines.append(f"| {key} | {_number(value)} |")
    return lines


def _versions_table(run: Mapping[str, Any]) -> list[str]:
    """Секция «Окружение»: Python и версии пакетов (REQ-14)."""
    versions = run.get("versions") or {}
    lines = ["| Параметр | Значение |", "|---|---|"]
    for name in sorted(versions):
        lines.append(f"| {name} | {_number(versions[name])} |")
    return lines


def _environment_config(
    run: Mapping[str, Any], rubq: Mapping[str, Any] | None = None
) -> list[str]:
    """Блок «Окружение/конфиг»: параметры прогона, устройства и коллекции."""
    collection = run.get("collection") or {}
    ef_construct = run.get("ef_construct")
    if ef_construct is None and isinstance(collection, Mapping):
        ef_construct = collection.get("ef_construct")
    fields = (
        "config_hash",
        "collection_name",
        "hnsw_ef",
        "ef_construct",
        "hnsw_ef_source",
        "effective_ef",
        "embedder_model",
        "embedding_device",
        "embedding_dtype",
        "sparse_model",
        "sparse_device",
        "sparse_dtype",
        "qdrant_server_version",
        "cold",
        "warm_duration_s",
        "peak_rss_mb",
    )
    lines = [
        "### Окружение/конфиг",
        "",
        "| Параметр | Значение |",
        "|---|---|",
    ]
    for name in fields:
        value = ef_construct if name == "ef_construct" else run.get(name)
        if name == "hnsw_ef" and value is None:
            # В отчёте фиксируем именно null: search-time параметр не хранится
            # в конфиге коллекции (research-E3-T1 §3 п.8).
            lines.append(f"| {name} | null |")
            continue
        lines.append(f"| {name} | {_number(value)} |")
    if isinstance(rubq, Mapping) and rubq:
        lines.extend(
            [
                f"| collection (RuBQ 2.0) | {_number(rubq.get('collection'))} |",
                f"| subset_sha256 (RuBQ 2.0) | {_number(rubq.get('subset_sha256'))} |",
            ]
        )
    lines.append(
        "| hnsw_ef (примечание) | server default: search-time параметр не "
        "передаётся; effective_ef = max(ef_construct, prefetch) |"
    )
    versions = run.get("versions") or {}
    if isinstance(versions, Mapping) and versions:
        rendered = ", ".join(
            f"{name}={_number(versions[name])}" for name in sorted(versions)
        )
        lines.append(f"| versions | {rendered} |")
    else:
        lines.append("| versions | н/д |")
    return lines


def _retrieval_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Слой 2»: retrieval по режимам или плоский smoke-формат."""
    metrics = run.get("metrics")
    retrieval = metrics.get("retrieval") if isinstance(metrics, Mapping) else None
    if isinstance(retrieval, Mapping) and retrieval:
        modes = [
            str(mode) for mode in (run.get("modes") or []) if str(mode) in retrieval
        ]
        if not modes:
            modes = sorted(str(mode) for mode in retrieval)
        keys = sorted(
            {
                str(key)
                for mode in modes
                for key in ((retrieval.get(mode) or {}).get("overall") or {})
            }
        )
        if keys:
            lines = [
                "| Метрика | " + " | ".join(modes) + " |",
                "|---|" + "---|" * len(modes),
            ]
            for key in keys:
                values = [
                    _number(
                        ((retrieval.get(mode) or {}).get("overall") or {}).get(key)
                    )
                    for mode in modes
                ]
                lines.append(f"| {key} | " + " | ".join(values) + " |")
            return lines
    flat = run.get("retrieval") or {}
    return _metrics_table(flat if isinstance(flat, Mapping) else {})


def _hnsw_ablation_lines(hnsw_ablation: Mapping[str, Any] | None) -> list[str]:
    """Подсекция «Абляция ``hnsw_ef`` (не прод-путь)» (REQ-22, TECH-8).

    Числа берутся из ``hnsw_ef.json`` как есть и **не** смешиваются с
    основной таблицей retrieval. При отсутствии артефакта печатается явная
    пометка, а не пустая таблица.
    """
    variants = (
        hnsw_ablation.get("variants")
        if isinstance(hnsw_ablation, Mapping)
        else None
    )
    if (
        not isinstance(variants, Sequence)
        or isinstance(variants, (str, bytes))
        or not variants
    ):
        return ["не выполнялось (абляция вне прод-пути)"]
    lines = [
        "**Не прод-путь (REQ-22):** прямые `query_points` с "
        "`SearchParams(hnsw_ef=...)`, вне `SearchService`; числа не входят "
        "в основную таблицу retrieval.",
        "",
        "| ef | not_prod_path | recall@10 | recall@20 | p50 search_ms | "
        "p95 search_ms | samples |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant in variants:
        if not isinstance(variant, Mapping):
            continue
        ef = variant.get("ef")
        label = "server default" if ef is None else str(ef)
        cells = [
            label,
            _number(variant.get("not_prod_path")),
            _number(variant.get("recall_10")),
            _number(variant.get("recall_20")),
            _number(variant.get("p50_search_ms")),
            _number(variant.get("p95_search_ms")),
            _number(variant.get("samples")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _semantic_ablation_lines(
    semantic_ablation: Mapping[str, Any] | None,
) -> list[str]:
    """Секция-ссылка на отдельный отчёт semantic-абляции (REQ-20).

    Числа абляции **не** дублируются в основном отчёте: здесь только
    идентификатор прогона и путь к ``eval/results/<run_id>/report.md``.
    """
    if not isinstance(semantic_ablation, Mapping) or not semantic_ablation:
        return ["не выполнялось (абляция вне прод-пути)"]
    run_id = str(semantic_ablation.get("run_id") or "")
    if not run_id:
        return ["не выполнялось (абляция вне прод-пути)"]
    path = f"eval/results/{run_id}/report.md"
    return [
        "**Не прод-путь (REQ-20).** Отдельный отчёт semantic-абляции: "
        f"`{path}` (chunker=semantic, chunker_version="
        f"{_number(semantic_ablation.get('chunker_version'))}, "
        f"документов={_number(semantic_ablation.get('documents_total'))}, "
        f"чанков={_number(semantic_ablation.get('chunks_total'))}).",
        "",
        f"[{path}]({path})",
    ]


def _rerank_lines(rerank: Mapping[str, Any] | None) -> list[str]:
    """Секция «Реранк»: 9 точек 20/30/50 × повторы (REQ-10, AC-6).

    Числа берутся из ``rerank.json`` (``table``/``by_candidate``/
    ``budget_guard``) без пересчёта. Если артефакта нет — явная пометка.
    """
    if not isinstance(rerank, Mapping) or not rerank:
        return [NOT_RUN_ARTIFACT]

    reranker = rerank.get("reranker") or {}
    lines = [
        "**Модель:** "
        f"`{_number(reranker.get('model_name'))}` "
        f"({_number(reranker.get('provider'))}, "
        f"{_number(reranker.get('device'))}/{_number(reranker.get('dtype'))}); "
        f"top_k={_number(rerank.get('top_k'))}, "
        f"prefetch={_number(rerank.get('prefetch'))}, "
        f"вопросов={len(rerank.get('questions') or ())}.",
        "",
    ]

    table = rerank.get("table")
    if isinstance(table, Sequence) and not isinstance(table, (str, bytes)) and table:
        lines.extend(
            [
                "| candidate | repeat | samples | rerank p50, ms | "
                "rerank p95, ms | total p50, ms | total p95, ms | "
                "nDCG@10 | Recall@10 | queries_failed |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in table:
            if not isinstance(row, Mapping):
                continue
            cells = [
                _number(row.get("candidate")),
                _number(row.get("repeat")),
                _number(row.get("samples")),
                _number(row.get("rerank_p50_ms")),
                _number(row.get("rerank_p95_ms")),
                _number(row.get("total_p50_ms")),
                _number(row.get("total_p95_ms")),
                _number(row.get("ndcg_10")),
                _number(row.get("recall_10")),
                _number(row.get("queries_failed")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines.extend(
            [
                "Таблица по повторам не найдена в артефакте; ниже только "
                "агрегаты по кандидатам.",
                "",
            ]
        )

    aggregates = rerank.get("by_candidate")
    if isinstance(aggregates, Sequence) and aggregates:
        lines.extend(
            [
                "**Агрегаты по кандидатам:**",
                "",
                "| candidate | samples | rerank p50, ms | rerank p95, ms | "
                "total p50, ms | total p95, ms | nDCG@10 | Recall@10 | "
                "queries_failed |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in aggregates:
            if not isinstance(row, Mapping):
                continue
            cells = [
                _number(row.get("candidate")),
                _number(row.get("samples")),
                _number(row.get("rerank_p50_ms")),
                _number(row.get("rerank_p95_ms")),
                _number(row.get("total_p50_ms")),
                _number(row.get("total_p95_ms")),
                _number(row.get("ndcg_10")),
                _number(row.get("recall_10")),
                _number(row.get("queries_failed")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    budget = rerank.get("budget_guard")
    if isinstance(budget, Mapping) and budget:
        lines.extend(
            [
                "**Бюджет-гард:**",
                "",
                "| Параметр | Значение |",
                "|---|---|",
            ]
        )
        for key in (
            "budget_minutes",
            "first_repeat_seconds",
            "forecast_minutes",
            "repeats_requested",
            "repeats_used",
            "triggered",
            "note",
        ):
            lines.append(f"| {key} | {_number(budget.get(key))} |")
        requested = budget.get("repeats_requested")
        used = budget.get("repeats_used")
        if isinstance(used, int) and isinstance(requested, int) and used < requested:
            lines.append(
                f"> **Повторов: {used} из {requested}** — бюджет-гард "
                "сократил прогон; таблица неполная, числа публикуются как есть."
            )
            if used == 2:
                lines.append(
                    "> **Пометка AC-6:** при 2 повторах вместо 3 устойчивость "
                    "latency ниже; 9 точек не достигнуто."
                )
        lines.append("")

    lines.append(f"- `peak_rss_mb` (реранк): {_format_rss(rerank.get('peak_rss_mb'))}")
    lines.append(f"- `duration_s` (реранк): {_number(rerank.get('duration_s'))}")
    return lines


def _rubq_lines(rubq: Mapping[str, Any] | None) -> list[str]:
    """Секция «RuBQ 2.0»: отдельный relative baseline (REQ-21, AC-7).

    Числа не смешиваются с локальными метриками и не сравниваются с
    официальным лидербордом: подвыборка 200/5000 фиксирована в
    ``subset_sha256``.
    """
    if not isinstance(rubq, Mapping) or not rubq:
        return [NOT_RUN_ARTIFACT]

    queries = rubq.get("queries")
    passages = rubq.get("passages")
    lines = [
        "> **relative baseline, subset** — не сравнивать с официальным "
        "лидербордом RuBQ; числа получены на детерминированной подвыборке "
        f"{_number(queries)} запросов / {_number(passages)} пассажей и **не** "
        "смешиваются с локальными метриками.",
        "",
    ]

    metrics = rubq.get("metrics") or {}
    if isinstance(metrics, Mapping) and metrics:
        lines.extend(
            [
                "| Метрика | Значение |",
                "|---|---|",
            ]
        )
        for key in (
            "recall@10",
            "recall@50",
            "ndcg@10",
            "mrr@10",
            "hit_rate@50",
        ):
            if key in metrics:
                lines.append(f"| {key} | {_number(metrics[key])} |")
        lines.append("")

    ci95 = rubq.get("ci95") or {}
    if isinstance(ci95, Mapping) and ci95:
        lines.extend(
            [
                "**CI 95% (percentile bootstrap):**",
                "",
                "| Метрика | value | lo 2.5% | hi 97.5% |",
                "|---|---|---|---|",
            ]
        )
        for key in ("recall@10", "recall@50", "ndcg@10", "mrr@10"):
            bounds = ci95.get(key)
            if not isinstance(bounds, Mapping):
                continue
            lines.append(
                f"| {key} | {_number(bounds.get('value'))} | "
                f"{_number(bounds.get('lo'))} | {_number(bounds.get('hi'))} |"
            )
        lines.append("")

    lines.extend(
        [
            "| Параметр | Значение |",
            "|---|---|",
            f"| dataset | {_number(rubq.get('dataset') or 'rubq2')} |",
            f"| queries | {_number(queries)} |",
            f"| usable_queries | {_number(rubq.get('usable_queries'))} |",
            f"| queries_failed | {_number(rubq.get('queries_failed'))} |",
            f"| indexed | {_number(rubq.get('indexed'))} |",
            f"| passages | {_number(passages)} |",
            f"| subset_sha256 | {_number(rubq.get('subset_sha256'))} |",
            f"| collection | {_number(rubq.get('collection'))} |",
            f"| config_hash | {_number(rubq.get('config_hash'))} |",
            f"| top_k | {_number(rubq.get('top_k'))} |",
            f"| prefetch | {_number(rubq.get('prefetch'))} |",
            f"| embedder_model | {_number(rubq.get('embedder_model'))} |",
            f"| cold | {_number(rubq.get('cold'))} |",
            f"| cold_duration_s | {_number(rubq.get('cold_duration_s'))} |",
            f"| warm_duration_s | {_number(rubq.get('warm_duration_s'))} |",
            f"| peak_rss_mb | {_format_rss(rubq.get('peak_rss_mb'))} |",
            f"| note | {_number(rubq.get('note'))} |",
        ]
    )
    return lines


def _ci_lines(ci95: Sequence[Mapping[str, Any]] | None) -> list[str]:
    """Секция «CI 95%»: bootstrap-интервалы локальных метрик (REQ-13).

    ``value`` — macro-среднее per-query значений, совпадает с ``run.json``;
    ``lo``/``hi`` — percentile bootstrap (paired, seed=42).
    """
    if not ci95:
        return [NOT_RUN_ARTIFACT]
    lines = [
        "Paired percentile bootstrap (`n=1000`, `seed=42`) по per-query "
        "значениям; `mean` совпадает с macro-средним `run.json`.",
        "",
        "| mode | Метрика | mean | lo 2.5% | hi 97.5% | n |",
        "|---|---|---|---|---|---|",
    ]
    for row in ci95:
        if not isinstance(row, Mapping):
            continue
        lines.append(
            f"| {_number(row.get('mode'))} | {_number(row.get('metric'))} | "
            f"{_number(row.get('value'))} | {_number(row.get('lo'))} | "
            f"{_number(row.get('hi'))} | {_number(row.get('n'))} |"
        )
    return lines


def _cost_lines(
    run: Mapping[str, Any],
    *,
    rubq: Mapping[str, Any] | None = None,
    rerank: Mapping[str, Any] | None = None,
    hnsw_ablation: Mapping[str, Any] | None = None,
) -> list[str]:
    """Секция «Стоимость»: cold/warm, RSS и время фаз (REQ-13)."""
    lines = ["| Параметр | Значение |", "|---|---|"]
    cold = run.get("cold")
    lines.append(f"| cold | {_number(cold)} |")
    lines.append(f"| duration_s | {_number(run.get('duration_s'))} |")
    lines.append(f"| warm_duration_s | {_number(run.get('warm_duration_s'))} |")
    lines.append(f"| peak_rss_mb | {_format_rss(run.get('peak_rss_mb'))} |")
    lines.append(f"| Пик RSS, МБ | {_format_rss(run.get('peak_rss_mb'))} |")

    durations = run.get("durations_ms") or {}
    if isinstance(durations, Mapping) and durations:
        lines.extend(["", "**Время фаз, мс:**", "", "| Фаза | мс |", "|---|---|"])
        for key in sorted(durations):
            lines.append(f"| {key} | {_number(durations[key])} |")

    latency = run.get("latency") or {}
    if isinstance(latency, Mapping) and latency:
        lines.extend(
            [
                "",
                "**Latency по режимам:**",
                "",
                "| mode | samples | embedding p50 | search p50 | rerank p50 | "
                "total p50 | total p95 | total max |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for mode in sorted(latency):
            values = latency[mode]
            if not isinstance(values, Mapping):
                continue
            cells = [
                str(mode),
                _number(values.get("samples")),
                _number(values.get("embedding_p50_ms")),
                _number(values.get("search_p50_ms")),
                _number(values.get("rerank_p50_ms")),
                _number(values.get("total_p50_ms")),
                _number(values.get("total_p95_ms")),
                _number(values.get("total_max_ms")),
            ]
            lines.append("| " + " | ".join(cells) + " |")

    artifact_rss = [
        (label, artifact.get("peak_rss_mb"))
        for label, artifact in (
            ("RuBQ 2.0", rubq),
            ("реранк", rerank),
            ("hnsw_ef", hnsw_ablation),
        )
        if isinstance(artifact, Mapping) and artifact.get("peak_rss_mb") is not None
    ]
    if artifact_rss:
        lines.extend(
            [
                "",
                "**Пик RSS по артефактам:**",
                "",
                "| Артефакт | peak_rss_mb |",
                "|---|---|",
            ]
        )
        for label, value in artifact_rss:
            lines.append(f"| {label} | {_format_rss(value)} |")
    return lines


def _parent_mode_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Слой 3»: ParentRecall/AnswerContainment по режимам (REQ-9)."""
    parent = run.get("metrics", {}).get("parent") if isinstance(
        run.get("metrics"), Mapping
    ) else None
    if not isinstance(parent, Mapping) or not parent:
        # Smoke-формат E1: плоский ``run["parent"]``.
        flat = run.get("parent") or {}
        return _metrics_table(flat if isinstance(flat, Mapping) else {})

    modes = [
        str(mode)
        for mode in (run.get("modes") or [])
        if str(mode) in parent
    ]
    if not modes:
        modes = sorted(str(mode) for mode in parent)
    keys = (
        "parent_recall@1",
        "parent_recall@5",
        "parent_recall@10",
        "answer_containment@1",
        "answer_containment@5",
        "answer_containment@10",
        "questions",
    )
    lines = [
        "| Метрика | " + " | ".join(modes) + " |",
        "|---|" + "---|" * len(modes),
    ]
    for key in keys:
        values = [
            _number((parent.get(mode) or {}).get("overall", {}).get(key))
            for mode in modes
        ]
        lines.append(f"| {key} | " + " | ".join(values) + " |")

    diagnostics = run.get("parent_diagnostics") or {}
    if isinstance(diagnostics, Mapping) and diagnostics:
        lines.extend(["", "**Диагностика:**"])
        for name in sorted(diagnostics):
            lines.append(f"- `{name}`: {_number(diagnostics[name])}")

    assembly = run.get("parent_assembly") or {}
    if isinstance(assembly, Mapping) and assembly:
        lines.append(
            "- `parent_assembly`: "
            f"mode={_number(assembly.get('mode'))}, "
            f"parents_total={_number(assembly.get('parents_total'))}, "
            f"chunks_total={_number(assembly.get('chunks_total'))}"
        )

    for mode in modes:
        groups = (parent.get(mode) or {}).get("by_question_type") or {}
        if not isinstance(groups, Mapping) or not groups:
            continue
        lines.extend(
            [
                "",
                f"#### {mode}: разбивка по question_type",
                "",
                "| question_type | parent_recall@1 | parent_recall@5 | "
                "parent_recall@10 | answer_containment@1 | "
                "answer_containment@5 | answer_containment@10 | questions |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for label in sorted(groups):
            values = groups[label]
            if not isinstance(values, Mapping):
                continue
            cells = [_number(values.get(key)) for key in keys]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _cutoff_lines(
    run: Mapping[str, Any],
    rerank: Mapping[str, Any] | None,
    rerank_cutoffs: Mapping[str, Any] | None = None,
) -> list[str]:
    """Секция «Срезы выдачи»: retrieval ``@10`` vs ``@20`` и срезы реранкера.

    Числа берутся из ``run.json`` (``metrics.retrieval``/``metrics.parent``)
    и ``rerank.json`` (``by_cutoff``) без пересчёта. Срез ``k`` — глубина
    выдачи: он не меняет ``rerank_ms``, потому что latency зависит от числа
    кандидатов, а не от того, сколько хитов показать.
    """
    lines: list[str] = []
    metrics = run.get("metrics") if isinstance(run.get("metrics"), Mapping) else {}
    retrieval = metrics.get("retrieval") if isinstance(metrics, Mapping) else None
    parent = metrics.get("parent") if isinstance(metrics, Mapping) else None
    modes = [
        str(mode)
        for mode in (run.get("modes") or ())
        if isinstance(retrieval, Mapping) and str(mode) in retrieval
    ]
    if not modes and isinstance(retrieval, Mapping):
        modes = sorted(str(mode) for mode in retrieval)
    if isinstance(parent, Mapping):
        for mode in parent:
            if str(mode) not in modes:
                modes.append(str(mode))
    if modes:
        retrieval_keys = {
            str(key)
            for mode in modes
            for key in (((retrieval or {}).get(mode) or {}).get("overall") or {})
        }
        parent_keys = (
            {
                str(key)
                for mode in parent
                for key in ((parent.get(mode) or {}).get("overall") or {})
            }
            if isinstance(parent, Mapping)
            else set()
        )
        entries: list[tuple[str, str]] = []
        for name in ("recall", "ndcg", "mrr", "precision"):
            for k in (10, 20):
                key = f"{name}@{k}"
                if key in retrieval_keys:
                    entries.append((key, "retrieval"))
        for name in ("parent_recall", "answer_containment"):
            for k in (10, 20):
                key = f"{name}@{k}"
                if key in parent_keys:
                    entries.append((key, "parent"))
        if entries:
            lines.extend(
                [
                    "**Retrieval: `@10` vs `@20` (macro по вопросам).**",
                    "",
                    "| Метрика | " + " | ".join(modes) + " |",
                    "|---|" + "---|" * len(modes),
                ]
            )
            for key, source_name in entries:
                source = parent if source_name == "parent" else retrieval
                cells = []
                for mode in modes:
                    overall = ((source or {}).get(mode) or {}).get("overall") or {}
                    cells.append(_number(overall.get(key)))
                lines.append(f"| {key} | " + " | ".join(cells) + " |")
            lines.append("")

    by_cutoff = None
    if isinstance(rerank_cutoffs, Mapping):
        by_cutoff = rerank_cutoffs.get("by_candidate_k")
    if by_cutoff is None and isinstance(rerank, Mapping):
        by_cutoff = rerank.get("by_cutoff")
        if by_cutoff is None:
            by_cutoff = rerank.get("by_candidate_k")
        section = rerank.get("rerank")
        if by_cutoff is None and isinstance(section, Mapping):
            by_cutoff = section.get("by_cutoff")
    if isinstance(by_cutoff, Sequence) and not isinstance(by_cutoff, (str, bytes)):
        rows = [row for row in by_cutoff if isinstance(row, Mapping)]
        if rows:
            lines.extend(
                [
                    "**Реранк: качество при срезах выдачи (кандидат × k).**",
                    "",
                    "| candidate | k | nDCG@k | Recall@k | MRR@k | "
                    "Precision@k | questions |",
                    "|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in rows:
                cells = [
                    _number(row.get("candidate")),
                    _number(row.get("k")),
                    _number(row.get("ndcg")),
                    _number(row.get("recall")),
                    _number(row.get("mrr")),
                    _number(row.get("precision")),
                    _number(row.get("questions")),
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    if lines:
        from eval.harness.cutoffs import LATENCY_NOTE

        lines.extend(
            [
                f"> **Пометка:** {LATENCY_NOTE}.",
                "> Срез `k` не влияет на `rerank_ms`, но напрямую влияет на "
                "качество выдачи: nDCG/Recall/Precision считаются по первым "
                "`k` хитам уже полученного ранжирования.",
            ]
        )
        return lines
    return [NOT_RUN_ARTIFACT]


def _failure_lines(
    run: Mapping[str, Any],
    failures: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    """Секция «Ошибки»: счётчики по стадиям и журнал (REQ-16).

    ``run.json`` даёт ``failed_by_stage``; ``failures`` (строки
    ``failures.jsonl``) уточняют тип ошибки. Текст сообщения обрезается до
    200 символов: полные тексты документов в отчёт не попадают.
    """
    failed_by_stage = run.get("failed_by_stage")
    raw_failures = failures if failures is not None else run.get("failures") or ()
    journal = [row for row in raw_failures if isinstance(row, Mapping)]
    plain = [row for row in raw_failures if not isinstance(row, Mapping)]
    if isinstance(failed_by_stage, Mapping) and failed_by_stage:
        lines = ["| Стадия | failed |", "|---|---|"]
        for stage in sorted(failed_by_stage):
            lines.append(f"| {stage} | {_number(failed_by_stage[stage])} |")
        lines.extend(["", "Источник: [failures.jsonl](failures.jsonl)."])
    elif journal:
        lines = ["| Стадия | Ошибок |", "|---|---|"]
        counts: dict[str, int] = {}
        for row in journal:
            stage = str(row.get("stage") or "unknown")
            counts[stage] = counts.get(stage, 0) + 1
        for stage in sorted(counts):
            lines.append(f"| {stage} | {counts[stage]} |")
    else:
        lines = ["Ошибок нет (`failures=[]`)."]

    if plain:
        lines = ["| # | Ошибка |", "|---|---|"]
        for index, failure in enumerate(plain, start=1):
            lines.append(f"| {index} | {_number(failure)} |")

    if journal:
        lines.extend(
            [
                "",
                "**Детали (первые 10):**",
                "",
                "| # | stage | error_type | message |",
                "|---|---|---|---|",
            ]
        )
        for index, row in enumerate(journal[:10], start=1):
            message = str(row.get("message") or "")
            if len(message) > 200:
                message = message[:197] + "..."
            message = message.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {index} | {_number(row.get('stage'))} | "
                f"{_number(row.get('error_type'))} | {message} |"
            )
    return lines


def _by_format_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Разбивка по форматам» из ``metrics.retrieval[mode].by_format``.

    E3 пишет разбивку по режимам (hybrid/dense_only); плоский
    ``run["retrieval"]["by_format"]`` остаётся fallback для smoke E1.
    """
    metrics = run.get("metrics")
    retrieval = metrics.get("retrieval") if isinstance(metrics, Mapping) else None
    if isinstance(retrieval, Mapping) and retrieval:
        modes = [
            str(mode) for mode in (run.get("modes") or []) if str(mode) in retrieval
        ]
        if not modes:
            modes = sorted(str(mode) for mode in retrieval)
        lines: list[str] = []
        for mode in modes:
            groups = (retrieval.get(mode) or {}).get("by_format") or {}
            if not isinstance(groups, Mapping) or not groups:
                continue
            by_name = {str(name): values for name, values in groups.items()}
            formats = sorted(by_name)
            keys = sorted(
                {
                    str(key)
                    for values in by_name.values()
                    if isinstance(values, Mapping)
                    for key in values
                    if not isinstance(values[key], Mapping)
                }
            )
            if not keys:
                continue
            lines.extend(
                [
                    "",
                    f"#### {mode}",
                    "",
                    "| Метрика | " + " | ".join(formats) + " |",
                    "|---|" + "---|" * len(formats),
                ]
            )
            for key in keys:
                cells = [
                    _number(
                        (by_name[name] or {}).get(key)
                        if isinstance(by_name[name], Mapping)
                        else None
                    )
                    for name in formats
                ]
                lines.append(f"| {key} | " + " | ".join(cells) + " |")
        if lines:
            return lines

    flat = run.get("retrieval") or {}
    groups = flat.get("by_format") if isinstance(flat, Mapping) else None
    if not isinstance(groups, Mapping) or not groups:
        return [NOT_RUN]
    lines = []
    for group in sorted(groups):
        values = groups[group]
        if not isinstance(values, Mapping):
            continue
        rendered = ", ".join(
            f"{key}={_number(values[key])}" for key in sorted(values)
        )
        lines.append(f"- `{group}`: {rendered}")
    return lines


def _reproducibility_lines(
    run: Mapping[str, Any],
    reproducibility: Mapping[str, Any] | None = None,
) -> list[str]:
    """Секция «Воспроизводимость»: drift warm-пары (AC-10, REQ-14).

    Если в ``run.json`` основного прогона поля ``reproducibility`` нет,
    используется запись warm-прогона того же ``config_hash``, найденная CLI
    (``source_run_id`` указывает, из какого прогона взяты числа).
    """
    effective = run.get("reproducibility")
    if not isinstance(effective, Mapping) or not effective:
        effective = reproducibility
    if not isinstance(effective, Mapping) or not effective:
        return ["не измерялось"]
    order = (
        "source_run_id",
        "compared_run_id",
        "metric_drift_pp",
        "metrics_compared",
        "tolerance_pp",
        "within_tolerance",
        "stub_bitwise_equal",
    )
    keys = [key for key in order if key in effective]
    keys.extend(sorted(str(key) for key in effective if str(key) not in order))
    lines = ["| Параметр | Значение |", "|---|---|"]
    for key in keys:
        lines.append(f"| {key} | {_number(effective.get(key))} |")
    return lines


def _weights_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Веса моделей»: snapshot и ``weights_sha256`` (REQ-14, E5-T0b).

    Значения берутся из ``run.json → weights`` без пересчёта. Артефакты до
    E5-T0b поля не имеют: для них CLI (``python -m eval report``) вычисляет
    отпечатки при рендере; здесь без них печатается «н/д».
    """
    stored = run.get("weights")
    entries: list[tuple[str, Any]] = []
    if isinstance(stored, Mapping) and stored:
        for role in ("embedding", "sparse"):
            entries.append((role, stored.get(role)))
    else:
        entries = [
            (
                "embedding",
                {"model": run.get("embedder_model")},
            ),
            ("sparse", {"model": run.get("sparse_model")}),
        ]

    lines = [
        "| Роль | Модель | snapshot | weights_sha256 | Файлов |",
        "|---|---|---|---|---|",
    ]
    for role, value in entries:
        if not isinstance(value, Mapping):
            lines.append(f"| {role} | н/д | н/д | н/д | н/д |")
            continue
        files = value.get("files")
        count = len(files) if isinstance(files, Mapping) else None
        digest = value.get("weights_sha256")
        lines.append(
            f"| {role} | {_number(value.get('model'))} | "
            f"{_number(value.get('snapshot'))} | "
            f"{_number(digest)} | {_number(count)} |"
        )
    lines.extend(
        [
            "",
            "Веса читаются из локального HF-кэша (`HF_HUB_OFFLINE=1`), сеть не "
            "используется. Правило проекта: одно имя модели = одни веса; "
            "фактические файлы фиксируются `weights_sha256`.",
        ]
    )
    return lines


def _integrity_lines(
    run: Mapping[str, Any], integrity_summary: Mapping[str, Any] | None
) -> list[str]:
    """Секция «Слой 1»: ``integrity_summary.json`` из E2 или ссылка на E2."""
    integrity = run.get("integrity")
    if isinstance(integrity, Mapping) and integrity:
        return _metrics_table(integrity)

    by_chunker = (
        integrity_summary.get("by_chunker")
        if isinstance(integrity_summary, Mapping)
        else None
    )
    if isinstance(by_chunker, Mapping) and by_chunker:
        chunker = str(run.get("chunker") or "")
        names = [chunker] if chunker in by_chunker else sorted(
            str(name) for name in by_chunker
        )
        keys = (
            "documents",
            "chunks_total",
            "failed_documents",
            "chunk_tokens_p50",
            "chunk_tokens_p95",
            "empty_chunks_share",
            "duplicate_chunks_share",
            "header_coverage",
            "parent_id_coverage",
            "text_coverage",
            "table_ratio",
            "overflow_share",
        )
        lines = [
            "| Метрика | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for key in keys:
            cells = [
                _number(
                    (by_chunker.get(name) or {}).get(key)
                    if isinstance(by_chunker.get(name), Mapping)
                    else None
                )
                for name in names
            ]
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.extend(
            [
                "",
                "Источник: `eval/datasets/local/integrity_summary.json` (E2).",
            ]
        )
        return lines

    return [
        "Слой 1 считается в E2 и в E3 не пересчитывался: "
        "см. `eval/datasets/local/integrity.csv` (E2 integrity)."
    ]


def _labels_audit(run: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """``run["labels"]["audit"]`` или ``None`` (REQ-26)."""
    labels = run.get("labels")
    if not isinstance(labels, Mapping):
        return None
    audit = labels.get("audit")
    return audit if isinstance(audit, Mapping) and audit else None


def _audit_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Аудит эталонов»: agreement и флаг ``labels_unreliable``.

    Числа берутся из ``run.json`` (``labels.audit``) без пересчёта; при
    отсутствии аудита печатается явная пометка, а не пустая таблица.
    """
    audit = _labels_audit(run)
    if audit is None:
        return ["не выполнялось (аудит эталонов не подключён)"]

    reliable = audit.get("reliable")
    unreliable = audit.get("labels_unreliable")
    if unreliable is None:
        unreliable = reliable is False
    lines = [
        "| Параметр | Значение |",
        "|---|---|",
        f"| sampled | {_number(audit.get('sampled'))} |",
        f"| agreed | {_number(audit.get('agreed'))} |",
        f"| disagreed | {_number(audit.get('disagreed'))} |",
        f"| audit_agreement | {_number(audit.get('agreement'))} |",
        f"| sample_seed | {_number(audit.get('sample_seed'))} |",
        f"| audit_version | {_number(audit.get('audit_version'))} |",
        f"| source_sha256 | {_number(audit.get('source_sha256'))} |",
        f"| reliable | {_number(reliable)} |",
        f"| labels_unreliable | {_number(unreliable)} |",
    ]
    if unreliable:
        lines.extend(
            [
                "",
                "> **labels_unreliable:** согласие аудита "
                f"{_number(audit.get('agreement'))} ниже порога 0.9 — "
                "эталоны требуют пересмотра до публикации метрик.",
            ]
        )
    return lines


def _audit_threat_lines(run: Mapping[str, Any]) -> list[str]:
    """Предупреждение в «Угрозах валидности» при ``labels_unreliable``."""
    audit = _labels_audit(run)
    if audit is None:
        return []
    reliable = audit.get("reliable")
    unreliable = audit.get("labels_unreliable")
    if unreliable is None:
        unreliable = reliable is False
    if not unreliable:
        return []
    return [
        "- **labels_unreliable (REQ-26):** согласие аудита эталонов "
        f"{_number(audit.get('agreement'))} < 0.9 "
        f"({_number(audit.get('agreed'))} agree / "
        f"{_number(audit.get('sampled'))} sampled) — метрики построены на "
        "спорных эталонах; нужен пересмотр промпта/разметки."
    ]


def _validity_lines(
    run: Mapping[str, Any],
    *,
    rubq: Mapping[str, Any] | None = None,
    rerank: Mapping[str, Any] | None = None,
    hnsw_ablation: Mapping[str, Any] | None = None,
) -> list[str]:
    """Секция «Угрозы валидности» из фактов ``run.json`` (REQ-13).

    Stub-прогон сохраняет прежний текст smoke-угроз; боевой прогон получает
    угрозы из модели/устройства/корпуса/коллекции этого прогона плюс
    фиксированные RISK-1/2/5/6/8/13 (по фактам артефактов) и F-03.
    """
    model = str(run.get("embedder_model") or "")
    if not model or model.startswith("stub"):
        return _audit_threat_lines(run) + [
            "- Stub-эмбеддер и stub-sparse детерминированы, но **не семантические**: "
            "метрики проверяют проводку и формулы, а не качество поиска.",
            "- Корпус smoke — 3 синтетических Markdown-документа, а не реальные "
            "14 форматов; числа не переносятся на прод-корпус.",
            "- Latency зависит от машины и не является результатом бенчмарка.",
            "- Сеть и веса моделей в smoke не используются (REQ-15, AC-9).",
        ]

    documents = run.get("documents")
    if documents is None:
        documents = run.get("documents_indexed")
    failed_documents = run.get("failed_documents")
    if isinstance(failed_documents, (list, tuple)):
        failed_text = str(len(failed_documents))
    elif failed_documents is not None:
        failed_text = _number(failed_documents)
    else:
        failed_by_stage = run.get("failed_by_stage")
        if isinstance(failed_by_stage, Mapping) and failed_by_stage:
            failed_text = "н/д (failed_by_stage: " + ", ".join(
                f"{stage}={_number(failed_by_stage[stage])}"
                for stage in sorted(failed_by_stage)
            ) + ")"
        else:
            failed_text = "н/д"
    cold = run.get("cold")
    if cold is True:
        cold_text = "cold"
    elif cold is False:
        cold_text = "warm"
    else:
        cold_text = "н/д"
    lines = [
        f"- Эмбеддер `{model}` ({_number(run.get('embedding_device'))}/"
        f"{_number(run.get('embedding_dtype'))}), sparse "
        f"`{_number(run.get('sparse_model'))}` "
        f"({_number(run.get('sparse_device'))}/{_number(run.get('sparse_dtype'))}).",
        f"- Корпус: {_number(documents)} документов, "
        f"{_number(run.get('chunks_total'))} чанков; "
        f"failed_documents={failed_text}; "
        f"queries_failed={_number(run.get('queries_failed'))}.",
        f"- Прогон {cold_text}; коллекция `{_number(run.get('collection_name'))}`.",
        "- Latency зависит от машины и не является результатом бенчмарка.",
        "- Веса читаются из локального HF-кэша (`HF_HUB_OFFLINE=1`), "
        "сеть к HF не используется.",
    ]
    lines.append(
        "- **F-03 (mutable ref):** ревизия по умолчанию (`main`) — mutable "
        "ref; подмена весов под тем же именем не меняет `config_hash`. "
        "Правило проекта: новая версия получает новое имя модели или "
        "явную ревизию (`EMBEDDING_REVISION=<sha>`); фактические веса "
        "зафиксированы по `weights_sha256` (см. «Веса моделей»). "
        "Переиндексация текущих чисел не требуется."
    )

    lines.extend(_audit_threat_lines(run))
    lines.extend(_risk_lines(run, rubq=rubq, rerank=rerank, hnsw_ablation=hnsw_ablation))
    return lines


def _risk_lines(
    run: Mapping[str, Any],
    *,
    rubq: Mapping[str, Any] | None = None,
    rerank: Mapping[str, Any] | None = None,
    hnsw_ablation: Mapping[str, Any] | None = None,
) -> list[str]:
    """Фиксированные RISK-1/2/5/6/8/13 с фактами артефактов (REQ-13)."""
    cold = "cold" if run.get("cold") is True else (
        "warm" if run.get("cold") is False else "н/д"
    )
    lines = [
        f"- **RISK-1 (cold-индексация):** прогон {cold}, "
        f"`duration_s`={_number(run.get('duration_s'))}; корпус "
        f"{_number(run.get('documents'))} документов не сокращался — при "
        "замене на многотомный скан стоимость растёт линейно.",
    ]

    if isinstance(rerank, Mapping) and rerank:
        budget = rerank.get("budget_guard") or {}
        lines.append(
            "- **RISK-2 (latency реранка):** бюджет-гард "
            f"`triggered`={_number(budget.get('triggered'))}, "
            f"повторов {_number(budget.get('repeats_used'))}/"
            f"{_number(budget.get('repeats_requested'))}; latency публикуется "
            "как есть, даже при выходе за NFR."
        )
    else:
        lines.append(
            "- **RISK-2 (latency реранка):** реранк не выполнялся, "
            "latency-риск не измерен."
        )

    if isinstance(rubq, Mapping) and rubq:
        lines.append(
            "- **RISK-5 (подвыборка RuBQ):** "
            f"{_number(rubq.get('queries'))} запросов / "
            f"{_number(rubq.get('passages'))} пассажей — relative baseline, "
            "subset; не смешивается с локальными метриками и лидербордом."
        )
    else:
        lines.append(
            "- **RISK-5 (подвыборка RuBQ):** RuBQ 2.0 не выполнялся; "
            "внешняя подвыборка в отчёте отсутствует."
        )

    variants = (
        hnsw_ablation.get("variants") if isinstance(hnsw_ablation, Mapping) else None
    )
    ef_text = "абляция не выполнялась"
    if isinstance(variants, Sequence) and not isinstance(variants, (str, bytes)):
        efs = [
            "default" if variant.get("ef") is None else str(variant.get("ef"))
            for variant in variants
            if isinstance(variant, Mapping)
        ]
        ef_text = "точки " + ", ".join(efs) if efs else ef_text
    lines.append(
        "- **RISK-6 (HNSW приближённый):** `hnsw_ef` = null (server default), "
        f"`ef_construct`={_number(run.get('ef_construct'))}; {ef_text} — "
        "флуктуации возможны, стабильность проверяется повторным прогоном."
    )

    rss = [
        f"local={_format_rss(run.get('peak_rss_mb'))}",
    ]
    for label, artifact in (("rubq", rubq), ("rerank", rerank), ("hnsw_ef", hnsw_ablation)):
        if isinstance(artifact, Mapping) and artifact.get("peak_rss_mb") is not None:
            rss.append(f"{label}={_format_rss(artifact.get('peak_rss_mb'))}")
    lines.append(
        "- **RISK-8 (OOM):** `peak_rss_mb`: " + ", ".join(rss) + "; фазы "
        "последовательные, guard по RSS."
    )

    lines.append(
        "- **RISK-13 (связанные форматы):** `doc`/`odt`/`rtf` содержат один "
        "логический документ (research-04); разбивка по форматам — "
        "направление, а не вывод «формат X лучше»."
    )
    return lines


def render_report(
    run: Mapping[str, Any],
    *,
    title: str,
    integrity_summary: Mapping[str, Any] | None = None,
    hnsw_ablation: Mapping[str, Any] | None = None,
    semantic_ablation: Mapping[str, Any] | None = None,
    rubq: Mapping[str, Any] | None = None,
    rerank: Mapping[str, Any] | None = None,
    rerank_cutoffs: Mapping[str, Any] | None = None,
    ci95: Sequence[Mapping[str, Any]] | None = None,
    failures: Sequence[Mapping[str, Any]] | None = None,
    reproducibility: Mapping[str, Any] | None = None,
) -> str:
    """Рендерит Markdown-отчёт со всеми секциями REQ-13.

    Args:
        run: содержимое ``run.json`` (mapping; не мутируется).
        title: заголовок отчёта (обычно «Eval run …»).
        integrity_summary: содержимое ``integrity_summary.json`` (E2) для
            секции «Слой 1»; ``None`` — честная ссылка на артефакты E2.
        hnsw_ablation: содержимое ``hnsw_ef.json`` (E4-T4) для отдельной
            подсекции абляции; ``None`` — пометка «не выполнялось».
        semantic_ablation: ``run.json`` semantic-абляции (REQ-20); в основной
            отчёт попадает только ссылка, числа — в отдельном артефакте.
        rubq: ``rubq``-секция ``run.json`` baseline (E4-T2); ``None`` —
            пометка «не выполнялось». Не смешивается с локальными метриками.
        rerank: содержимое ``rerank.json`` (E4-T3): 9 точек, бюджет-гард.
        rerank_cutoffs: ``rerank_cutoffs.json`` (E6-T2): срезы 10/5/3;
            ``None`` — секция берёт ``by_cutoff`` из ``rerank``.
        ci95: строки bootstrap CI локальных метрик (:mod:`eval.report.ci`).
        failures: строки ``failures.jsonl`` для секции «Ошибки».
        reproducibility: ``reproducibility`` warm-прогона того же
            ``config_hash``, если в ``run`` её нет (AC-10). Не мутируется.

    Returns:
        Markdown-строка, завершённая переводом строки.
    """
    if not isinstance(run, Mapping):
        raise TypeError(f"run must be a Mapping; got {type(run).__name__}")

    configuration = run.get("configuration") or {}

    sections: dict[str, list[str]] = {}

    sections["Окружение"] = (
        _versions_table(run) + [""] + _environment_config(run, rubq)
    )
    sections["Корпус"] = [
        "| Параметр | Значение |",
        "|---|---|",
        f"| Документов | {_number(run.get('documents'))} |",
        f"| Чанков | {_number(run.get('chunks_total'))} |",
        f"| Вопросов | {_number(run.get('questions'))} |",
        f"| Cold | {_number(run.get('cold'))} |",
    ]
    config_lines = [
        "| Параметр | Значение |",
        "|---|---|",
        f"| run_id | {_number(run.get('run_id'))} |",
        f"| config_hash | {_number(run.get('config_hash'))} |",
        f"| seed | {_number(run.get('seed'))} |",
    ]
    for key in (
        "chunker",
        "modes",
        "top_k",
        "prefetch",
        "rrf_k",
        "use_rerank",
        "index_run_id",
        "collection_name",
        "session_id",
        "space_id",
        "tenant_id",
    ):
        value = run.get(key)
        if value is None:
            continue
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            value = ", ".join(str(item) for item in value)
        config_lines.append(f"| {key} | {_number(value)} |")
    for key in sorted(configuration):
        config_lines.append(
            f"| {key} | {_number(configuration[key])} |"
        )
    sections["Конфигурация"] = config_lines
    sections["Слой 1 — целостность"] = _integrity_lines(run, integrity_summary)
    sections["Аудит эталонов"] = _audit_lines(run)
    sections["Слой 2 — retrieval"] = _retrieval_lines(run)
    sections["Абляция `hnsw_ef` (не прод-путь)"] = _hnsw_ablation_lines(
        hnsw_ablation
    )
    sections["Абляция `semantic` (не прод-путь)"] = _semantic_ablation_lines(
        semantic_ablation
    )
    sections["Слой 3 — достаточность контекста"] = _parent_mode_lines(run)
    sections["Срезы выдачи"] = _cutoff_lines(run, rerank, rerank_cutoffs)
    sections["Реранк"] = _rerank_lines(rerank)
    sections["RuBQ 2.0"] = _rubq_lines(rubq)
    sections["CI 95%"] = _ci_lines(ci95)
    sections["MIRACL"] = (
        [
            "не выполнялось: внешний baseline E4 — RuBQ 2.0 "
            "(см. отдельную секцию); MIRACL в этой итерации не запускался."
        ]
        if isinstance(rubq, Mapping) and rubq
        else [NOT_RUN]
    )
    sections["Разбивка по форматам"] = _by_format_lines(run)
    sections["Ошибки"] = _failure_lines(run, failures)
    sections["Стоимость"] = _cost_lines(
        run, rubq=rubq, rerank=rerank, hnsw_ablation=hnsw_ablation
    )
    sections["Воспроизводимость"] = _reproducibility_lines(run, reproducibility)
    sections["Веса моделей"] = _weights_lines(run)
    sections["Угрозы валидности"] = _validity_lines(
        run, rubq=rubq, rerank=rerank, hnsw_ablation=hnsw_ablation
    )

    lines = [f"# {title}", ""]
    for name in REQUIRED_SECTIONS:
        lines.extend([f"## {name}", ""])
        lines.extend(sections.get(name, [NOT_RUN]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_rss(value: Any) -> str:
    """RSS форматируется отдельно: в отчёте нужны два знака после запятой."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.2f}"
    return "н/д"
