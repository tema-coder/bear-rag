"""Markdown-отчёт прогона: обязательные секции REQ-13 + «Воспроизводимость».

Единственная точка форматирования: числа берутся из ``run.json`` и больше
нигде не пересчитываются. Секции, которых в smoke нет (реранк, MIRACL),
печатаются явной пометкой «не выполнялось (smoke)», а не исчезают.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

__all__ = ["NOT_RUN", "REQUIRED_SECTIONS", "render_report"]

#: Текст-заглушка секции, которая в smoke не выполняется.
NOT_RUN: Final[str] = "не выполнялось (smoke)"

#: Обязательные секции REQ-13 в порядке отчёта.
REQUIRED_SECTIONS: Final[tuple[str, ...]] = (
    "Окружение",
    "Корпус",
    "Конфигурация",
    "Слой 1 — целостность",
    "Слой 2 — retrieval",
    "Абляция `hnsw_ef` (не прод-путь)",
    "Слой 3 — достаточность контекста",
    "Реранк",
    "MIRACL",
    "Разбивка по форматам",
    "Ошибки",
    "Стоимость",
    "Воспроизводимость",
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


def _environment_config(run: Mapping[str, Any]) -> list[str]:
    """Блок «Окружение/конфиг»: параметры прогона и устройства (E3-T4)."""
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
        "embedding_device",
        "embedding_dtype",
        "sparse_device",
        "sparse_dtype",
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


def _failure_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Ошибки»: счётчики по стадиям и ссылка на журнал (REQ-16)."""
    failed_by_stage = run.get("failed_by_stage")
    failures = run.get("failures") or []
    if isinstance(failed_by_stage, Mapping) and failed_by_stage:
        lines = ["| Стадия | failed |", "|---|---|"]
        for stage in sorted(failed_by_stage):
            lines.append(f"| {stage} | {_number(failed_by_stage[stage])} |")
        lines.extend(["", "Источник: [failures.jsonl](failures.jsonl)."])
    elif failures:
        lines = ["| # | Ошибка |", "|---|---|"]
        for index, failure in enumerate(failures, start=1):
            lines.append(f"| {index} | {_number(failure)} |")
    else:
        lines = ["Ошибок нет (`failures=[]`)."]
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


def _reproducibility_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Воспроизводимость»: drift warm-пары (AC-10, REQ-14)."""
    reproducibility = run.get("reproducibility")
    if not isinstance(reproducibility, Mapping) or not reproducibility:
        return ["не измерялось"]
    order = (
        "compared_run_id",
        "metric_drift_pp",
        "metrics_compared",
        "tolerance_pp",
        "within_tolerance",
        "stub_bitwise_equal",
    )
    keys = [key for key in order if key in reproducibility]
    keys.extend(
        sorted(str(key) for key in reproducibility if str(key) not in order)
    )
    lines = ["| Параметр | Значение |", "|---|---|"]
    for key in keys:
        lines.append(f"| {key} | {_number(reproducibility.get(key))} |")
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


def _validity_lines(run: Mapping[str, Any]) -> list[str]:
    """Секция «Угрозы валидности» из фактов ``run.json`` (REQ-13).

    Stub-прогон сохраняет прежний текст smoke-угроз; боевой прогон получает
    угрозы из модели/устройства/корпуса/коллекции этого прогона.
    """
    model = str(run.get("embedder_model") or "")
    if not model or model.startswith("stub"):
        return [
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
    if run.get("embedder_revision") is None or run.get("sparse_revision") is None:
        lines.append(
            "- Ревизии весов не зафиксированы (`embedder_revision`/"
            "`sparse_revision` = null): подмена весов на HF не изменит "
            "`config_hash` (F-03, принятый риск E3)."
        )
    return lines


def render_report(
    run: Mapping[str, Any],
    *,
    title: str,
    integrity_summary: Mapping[str, Any] | None = None,
    hnsw_ablation: Mapping[str, Any] | None = None,
) -> str:
    """Рендерит Markdown-отчёт со всеми секциями REQ-13.

    Args:
        run: содержимое ``run.json`` (mapping; не мутируется).
        title: заголовок отчёта (обычно «Offline smoke …»).
        integrity_summary: содержимое ``integrity_summary.json`` (E2) для
            секции «Слой 1»; ``None`` — честная ссылка на артефакты E2.
        hnsw_ablation: содержимое ``hnsw_ef.json`` (E4-T4) для отдельной
            подсекции абляции; ``None`` — пометка «не выполнялось».

    Returns:
        Markdown-строка, завершённая переводом строки.
    """
    if not isinstance(run, Mapping):
        raise TypeError(f"run must be a Mapping; got {type(run).__name__}")

    durations = run.get("durations_ms") or {}
    configuration = run.get("configuration") or {}

    sections: dict[str, list[str]] = {}

    sections["Окружение"] = _versions_table(run) + [""] + _environment_config(run)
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
    for key in sorted(configuration):
        config_lines.append(
            f"| {key} | {_number(configuration[key])} |"
        )
    sections["Конфигурация"] = config_lines
    sections["Слой 1 — целостность"] = _integrity_lines(run, integrity_summary)
    sections["Слой 2 — retrieval"] = _retrieval_lines(run)
    sections["Абляция `hnsw_ef` (не прод-путь)"] = _hnsw_ablation_lines(
        hnsw_ablation
    )
    sections["Слой 3 — достаточность контекста"] = _parent_mode_lines(run)
    sections["Реранк"] = [NOT_RUN]
    sections["MIRACL"] = [NOT_RUN]
    sections["Разбивка по форматам"] = _by_format_lines(run)
    sections["Ошибки"] = _failure_lines(run)
    cost_lines = ["| Параметр | Значение |", "|---|---|"]
    for key in sorted(durations):
        cost_lines.append(f"| {key} | {_number(durations[key])} |")
    cost_lines.append(
        f"| Пик RSS, МБ | {_format_rss(run.get('peak_rss_mb'))} |"
    )
    sections["Стоимость"] = cost_lines
    sections["Воспроизводимость"] = _reproducibility_lines(run)
    sections["Угрозы валидности"] = _validity_lines(run)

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
