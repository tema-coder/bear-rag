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
    retrieval = run.get("retrieval") or {}
    parent = run.get("parent") or {}
    failures = run.get("failures") or []
    configuration = run.get("configuration") or {}

    sections: dict[str, list[str]] = {}

    sections["Окружение"] = _versions_table(run)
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
    sections["Слой 2 — retrieval"] = _metrics_table(retrieval)
    sections["Слой 3 — достаточность контекста"] = _metrics_table(parent)
    sections["Реранк"] = [NOT_RUN]
    sections["MIRACL"] = [NOT_RUN]
    sections["Разбивка по форматам"] = _by_format_lines(run)
    if failures:
        error_lines = ["| # | Ошибка |", "|---|---|"]
        for index, failure in enumerate(failures, start=1):
            error_lines.append(f"| {index} | {_number(failure)} |")
        sections["Ошибки"] = error_lines
    else:
        sections["Ошибки"] = ["Ошибок нет (`failures=[]`)."]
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
