"""UI-помощники стенда: форматирование, таблицы, карточки (REQ-S1/S8…S13).

Pure-функции (``format_*``, ``*_rows``, ``preview_text``) не импортируют
Streamlit и тестируются offline. ``render_*`` лениво импортируют Streamlit.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import is_dataclass
from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import UUID

__all__ = [
    "DISPLAY_EMPTY",
    "branch_rows",
    "chunk_rows",
    "comparison_rows",
    "distribution_rows",
    "error_text",
    "final_child_rows",
    "format_config_hash",
    "format_duration_ms",
    "format_ms",
    "format_number",
    "format_score",
    "fused_rows",
    "history_rows",
    "model_rows",
    "parent_cards",
    "preview_text",
    "render_card",
    "render_dataframe",
    "render_error",
    "render_preview",
    "rerank_candidate_rows",
    "runs_rows",
    "search_results_rows",
    "table_chunk_rows",
    "timings_rows",
    "tree_lines",
]

DISPLAY_EMPTY = "—"


def format_number(value: Any, digits: int = 0) -> str:
    if value is None:
        return DISPLAY_EMPTY
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "0" if digits == 0 else f"{0.0:.{digits}f}"
    if digits <= 0:
        return f"{number:,.0f}".replace(",", " ")
    return f"{number:,.{digits}f}".replace(",", " ")


def format_score(value: Any, digits: int = 4) -> str:
    """Скоры: ``None`` → «—», ``nan/inf`` → 0.0 (REQ-R4)."""

    if value is None:
        return DISPLAY_EMPTY
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        number = 0.0
    return f"{number:.{digits}f}"


def format_ms(value: Any, digits: int = 1) -> str:
    if value is None:
        return DISPLAY_EMPTY
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        number = 0.0
    if number < 10:
        return f"{number:.3f} ms"
    return f"{number:.{digits}f} ms"


def format_duration_ms(value: Any) -> str:
    return format_ms(value)


def format_config_hash(value: Any, length: int = 16) -> str:
    if value is None:
        return DISPLAY_EMPTY
    text = str(value)
    return text if len(text) <= length else f"{text[:length]}…"


def preview_text(value: Any, limit: int = 120) -> str:
    """Однострочный preview без мутации исходной строки."""

    if value is None:
        return ""
    text = " ".join(str(value).split())
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _enum_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    return value


def _jsonish(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field: _jsonish(getattr(value, field))
            for field in value.__dataclass_fields__
        }
    return value


def chunk_rows(
    chunks: Iterable[Any],
    *,
    preview: int = 80,
) -> tuple[dict[str, Any], ...]:
    """Таблица чанков (REQ-S4): sequence/token/block/parent/breadcrumb/preview."""

    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        rows.append(
            {
                "sequence": _field(chunk, "sequence", 0),
                "token_count": _field(chunk, "token_count", 0),
                "block_type": _enum_value(_field(chunk, "block_type", "")),
                "parent_id": _field(chunk, "parent_id", ""),
                "parent_kind": _enum_value(_field(chunk, "parent_kind", "")),
                "chunk_order": _field(chunk, "chunk_order", 0),
                "breadcrumb": _field(chunk, "breadcrumb", "") or "",
                "text_preview": preview_text(_field(chunk, "text", ""), preview),
                "text_for_embedding_preview": preview_text(
                    _field(chunk, "text_for_embedding", "") or "", preview
                ),
            }
        )
    return tuple(rows)


def _is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(cell and set(cell) <= {"-", ":"} for cell in cells)


def table_chunk_rows(
    chunks: Iterable[Any],
    *,
    preview: int = 80,
) -> tuple[dict[str, Any], ...]:
    """Табличные чанки (REQ-S5): raw Markdown vs natural-language."""

    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        block_type = _enum_value(_field(chunk, "block_type", ""))
        if str(block_type) != "table":
            continue
        text = str(_field(chunk, "text", "") or "")
        embedding = str(_field(chunk, "text_for_embedding", "") or "")
        breadcrumb = str(_field(chunk, "breadcrumb", "") or "")
        table_lines = [line for line in text.splitlines() if line.strip().startswith("|")]
        separator_lines = [line for line in table_lines if _is_table_separator(line)]
        rows.append(
            {
                "sequence": _field(chunk, "sequence", 0),
                "table_lines": len(table_lines),
                "data_rows": max(0, len(table_lines) - len(separator_lines) - 1),
                "breadcrumb": breadcrumb,
                "embedding_has_breadcrumb": bool(breadcrumb and breadcrumb in embedding),
                "text_preview": preview_text(text, preview),
                "text_for_embedding_preview": preview_text(embedding, preview),
            }
        )
    return tuple(rows)


def distribution_rows(distribution: Mapping[str, int]) -> tuple[dict[str, Any], ...]:
    """Распределение чанков по ``block_type`` с долями."""

    total = sum(int(value) for value in distribution.values())
    rows: list[dict[str, Any]] = []
    for name in sorted(distribution):
        count = int(distribution[name])
        rows.append(
            {
                "block_type": name,
                "chunks": count,
                "share": f"{(count / total):.1%}" if total else "—",
            }
        )
    return tuple(rows)


def tree_lines(node: Any, *, limit: int = 500) -> tuple[str, ...]:
    """Плоское представление дерева документа (indent по глубине)."""

    lines: list[str] = []

    def walk(current: Any, depth: int) -> None:
        if current is None or len(lines) >= limit:
            return
        node_type = str(_field(current, "type", ""))
        text = preview_text(_field(current, "text", ""), 80)
        lines.append(f"{'  ' * depth}{node_type}: {text}")
        for child in _field(current, "children", ()) or ():
            walk(child, depth + 1)

    walk(node, 0)
    return tuple(lines)


def model_rows(options: Mapping[Any, Sequence[Any]]) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for role, role_options in options.items():
        role_name = _enum_value(role)
        for option in role_options:
            rows.append(
                {
                    "role": role_name,
                    "id": _field(option, "id", ""),
                    "provider": _field(option, "provider", ""),
                    "dimension": _field(option, "dimension"),
                    "available": "да" if _field(option, "available", False) else "нет",
                    "enabled": "да" if _field(option, "enabled", False) else "нет",
                    "loaded": "да" if _field(option, "loaded", False) else "нет",
                    "reason": _field(option, "reason", ""),
                }
            )
    return tuple(rows)


def runs_rows(runs: Iterable[Any]) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        rows.append(
            {
                "run_id": _field(run, "run_id", ""),
                "collection": _field(run, "collection", ""),
                "config_hash": format_config_hash(_field(run, "config_hash", "")),
                "points": _field(run, "points", 0),
                "searches": _field(run, "searches", 0),
                "document": _field(run, "document", ""),
                "updated_at": _field(run, "updated_at", ""),
                "stale": "да" if _field(run, "stale", False) else "нет",
            }
        )
    return tuple(rows)


def timings_rows(timings: Mapping[str, Any] | None) -> tuple[dict[str, Any], ...]:
    if not isinstance(timings, Mapping):
        return ()
    order = (
        "embedding_ms",
        "sparse_ms",
        "dense_search_ms",
        "sparse_search_ms",
        "fusion_ms",
        "rerank_ms",
        "parent_ms",
        "total_ms",
    )
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in order:
        if name not in timings:
            continue
        seen.add(name)
        rows.append({"stage": name, "ms": format_ms(timings.get(name))})
    for name in sorted(key for key in timings if key not in seen):
        rows.append({"stage": name, "ms": format_ms(timings.get(name))})
    return tuple(rows)


def search_results_rows(results: Iterable[Any], limit: int = 10) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for position, result in enumerate(results, start=1):
        if position > limit:
            break
        rows.append(
            {
                "rank": position,
                "score": format_score(_field(result, "score")),
                "rrf_score": format_score(_field(result, "rrf_score")),
                "parent_id": _field(result, "parent_id", ""),
                "parent_kind": _enum_value(_field(result, "parent_kind", "")),
                "breadcrumb": _field(result, "breadcrumb", "") or "",
                "matched_children": len(_field(result, "matched_children", ()) or ()),
                "text_preview": preview_text(_field(result, "text", ""), 160),
                "truncated": "да" if _field(result, "truncated", False) else "нет",
                "parent_missing": "да" if _field(result, "parent_missing", False) else "нет",
            }
        )
    return tuple(rows)


def _limited(hits: Iterable[Any], limit: int | None) -> tuple[Any, ...]:
    materialized = tuple(hits)
    if limit is None:
        return materialized
    return materialized[: max(0, int(limit))]


def branch_rows(
    hits: Iterable[Any],
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Ветка dense/sparse (REQ-S12): ранг с 1 и сырой скор."""

    rows: list[dict[str, Any]] = []
    for hit in _limited(hits, limit):
        rows.append(
            {
                "rank": _field(hit, "rank", 0),
                "chunk_id": _field(hit, "chunk_id", ""),
                "score": format_score(_field(hit, "score")),
            }
        )
    return tuple(rows)


def fused_rows(
    hits: Iterable[Any],
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """RRF-фузия (REQ-S11): rank, chunk_id, rrf_score и ранги/скоры веток."""

    rows: list[dict[str, Any]] = []
    for position, hit in enumerate(_limited(hits, limit), start=1):
        rows.append(
            {
                "rank": position,
                "chunk_id": _field(hit, "chunk_id", ""),
                "rrf_score": format_score(_field(hit, "rrf_score")),
                "dense_rank": _field(hit, "dense_rank") or DISPLAY_EMPTY,
                "dense_score": format_score(_field(hit, "dense_score")),
                "sparse_rank": _field(hit, "sparse_rank") or DISPLAY_EMPTY,
                "sparse_score": format_score(_field(hit, "sparse_score")),
            }
        )
    return tuple(rows)


def rerank_candidate_rows(
    hits: Iterable[Any],
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Кандидаты реранка N (REQ-S10): fused_rank, скоры и delta."""

    rows: list[dict[str, Any]] = []
    for hit in _limited(hits, limit):
        fused_rank = _field(hit, "fused_rank", 0)
        rerank_rank = _field(hit, "rerank_rank", 0)
        delta = _field(hit, "delta")
        if delta is None:
            delta = int(fused_rank) - int(rerank_rank)
        rows.append(
            {
                "fused_rank": fused_rank,
                "chunk_id": _field(hit, "chunk_id", ""),
                "rrf_score": format_score(_field(hit, "rrf_score")),
                "rerank_score": format_score(_field(hit, "rerank_score")),
                "delta": delta,
                "parent_id": _field(hit, "parent_id") or DISPLAY_EMPTY,
            }
        )
    return tuple(rows)


def final_child_rows(
    hits: Iterable[Any],
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Топ-``top_k`` детей после реранка (REQ-S9)."""

    rows: list[dict[str, Any]] = []
    for hit in _limited(hits, limit):
        rows.append(
            {
                "rerank_rank": _field(hit, "rerank_rank", 0),
                "chunk_id": _field(hit, "chunk_id", ""),
                "rerank_score": format_score(_field(hit, "rerank_score")),
                "rrf_score": format_score(_field(hit, "rrf_score")),
                "dense_score": format_score(_field(hit, "dense_score")),
                "sparse_score": format_score(_field(hit, "sparse_score")),
                "parent_id": _field(hit, "parent_id") or DISPLAY_EMPTY,
                "parent_kind": _enum_value(_field(hit, "parent_kind", "")),
                "text_preview": preview_text(_field(hit, "text_preview", ""), 140),
            }
        )
    return tuple(rows)


def parent_cards(results: Iterable[Any]) -> tuple[dict[str, Any], ...]:
    """Карточки итоговых родителей (REQ-S8) с полным текстом и флагами."""

    cards: list[dict[str, Any]] = []
    for position, result in enumerate(results, start=1):
        parent_id = _field(result, "parent_id") or _field(result, "chunk_id") or DISPLAY_EMPTY
        parent_kind = _enum_value(_field(result, "parent_kind", ""))
        breadcrumb = _field(result, "breadcrumb") or DISPLAY_EMPTY
        matched = tuple(_field(result, "matched_children", ()) or ())
        truncated = bool(_field(result, "truncated", False))
        parent_missing = bool(_field(result, "parent_missing", False))
        text = str(_field(result, "text", "") or "")
        title = (
            f"{position}. score={format_score(_field(result, 'score'))} · "
            f"{parent_kind} · `{parent_id}` · детей: {len(matched)}"
        )
        children = ", ".join(
            f"`{_field(child, 'chunk_id', '')}`"
            f" ({format_score(_field(child, 'rerank_score'))})"
            for child in matched
        )
        body = "\n".join(
            [
                (
                    f"**score:** {format_score(_field(result, 'score'))} · "
                    f"**rrf_score:** {format_score(_field(result, 'rrf_score'))}"
                ),
                f"**parent_id:** `{parent_id}` · **parent_kind:** `{parent_kind}`",
                f"**breadcrumb:** {breadcrumb}",
                f"**matched_children:** {len(matched)}"
                + (f" — {children}" if children else ""),
                "**truncated:** " + ("да" if truncated else "нет")
                + " · **parent_missing:** " + ("да" if parent_missing else "нет"),
                "",
                text or DISPLAY_EMPTY,
            ]
        )
        cards.append(
            {
                "position": position,
                "title": title,
                "body": body,
                "text": text,
                "parent_id": parent_id,
                "parent_kind": parent_kind,
                "breadcrumb": breadcrumb,
                "matched_children": len(matched),
                "truncated": truncated,
                "parent_missing": parent_missing,
            }
        )
    return tuple(cards)


def history_rows(records: Iterable[Any]) -> tuple[dict[str, Any], ...]:
    """История запросов сессии (REQ-S7)."""

    rows: list[dict[str, Any]] = []
    for number, record in enumerate(records, start=1):
        timings = _field(record, "timings", {}) or {}
        rows.append(
            {
                "n": number,
                "query": _field(record, "query", ""),
                "top_k": _field(record, "top_k", 0),
                "prefetch": _field(record, "prefetch", 0),
                "rerank_candidates": _field(record, "rerank_candidates", 0),
                "use_rerank": "да" if _field(record, "use_rerank", False) else "нет",
                "results": _field(record, "result_count", 0),
                "total_ms": format_ms(timings.get("total_ms")),
                "created_at": _field(record, "created_at", ""),
            }
        )
    return tuple(rows)


def comparison_rows(rows: Iterable[Any]) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    for row in rows:
        result.append(
            {
                "metric": _field(row, "metric", ""),
                "left": _jsonish(_field(row, "left")),
                "right": _jsonish(_field(row, "right")),
            }
        )
    return tuple(result)


def error_text(exc: BaseException) -> str:
    """Человекочитаемая ошибка без traceback и без секретов."""

    message = str(exc).strip()
    if not message:
        message = type(exc).__name__
    return message.splitlines()[0][:300]


# ----------------------------------------------------------------------
# Streamlit-рендеры (ленивый импорт)
# ----------------------------------------------------------------------


def render_dataframe(rows: Sequence[Mapping[str, Any]], *, empty_message: str = "Нет данных") -> None:
    import streamlit as st

    if not rows:
        st.info(empty_message)
        return
    st.dataframe(list(rows), width="stretch", hide_index=True)


def render_card(title: str, body: str) -> None:
    import streamlit as st

    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(body)


def render_preview(text: str, *, title: str = "Preview", limit: int = 1500) -> None:
    import streamlit as st

    st.markdown(f"**{title}**")
    st.code(preview_text(text, limit) or DISPLAY_EMPTY, language="markdown")


def render_error(exc: BaseException) -> None:
    import streamlit as st

    st.error(error_text(exc))
