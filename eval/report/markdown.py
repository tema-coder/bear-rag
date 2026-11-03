"""Markdown-отчёт прогона: 12 обязательных секций (REQ-13).

Единственная точка форматирования: числа берутся из ``run.json`` и больше
нигде не пересчитываются. Секции, которых в smoke нет (реранк, MIRACL),
печатаются явной пометкой «не выполнялось (smoke)», а не исчезают.
"""

from __future__ import annotations

from collections.abc import Mapping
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
    "Слой 3 — достаточность контекста",
    "Реранк",
    "MIRACL",
    "Разбивка по форматам",
    "Ошибки",
    "Стоимость",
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
    """Секция «Разбивка по форматам» из ``retrieval.by_format``."""
    retrieval = run.get("retrieval") or {}
    groups = retrieval.get("by_format") or {}
    if not isinstance(groups, Mapping) or not groups:
        return [NOT_RUN]
    lines: list[str] = []
    for group in sorted(groups):
        values = groups[group]
        if not isinstance(values, Mapping):
            continue
        rendered = ", ".join(
            f"{key}={_number(values[key])}" for key in sorted(values)
        )
        lines.append(f"- `{group}`: {rendered}")
    return lines


def render_report(run: Mapping[str, Any], *, title: str) -> str:
    """Рендерит Markdown-отчёт со всеми 12 секциями REQ-13.

    Args:
        run: содержимое ``run.json`` (mapping; не мутируется).
        title: заголовок отчёта (обычно «Offline smoke …»).

    Returns:
        Markdown-строка, завершённая переводом строки.
    """
    if not isinstance(run, Mapping):
        raise TypeError(f"run must be a Mapping; got {type(run).__name__}")

    durations = run.get("durations_ms") or {}
    integrity = run.get("integrity") or {}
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
    sections["Слой 1 — целостность"] = _metrics_table(integrity)
    sections["Слой 2 — retrieval"] = _retrieval_lines(run)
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
    sections["Угрозы валидности"] = [
        "- Stub-эмбеддер и stub-sparse детерминированы, но **не семантические**: "
        "метрики проверяют проводку и формулы, а не качество поиска.",
        "- Корпус smoke — 3 синтетических Markdown-документа, а не реальные "
        "14 форматов; числа не переносятся на прод-корпус.",
        "- Latency зависит от машины и не является результатом бенчмарка.",
        "- Сеть и веса моделей в smoke не используются (REQ-15, AC-9).",
    ]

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
