"""Экспорт прогона стенда (REQ-S14): run.json, chunks.jsonl, report.md.

Все данные проходят через ``stand.runs`` (санитайз non-finite float и
вычистка секретов). ``report.md`` воспроизводит конфигурацию, документ,
чанки, индекс и историю поисков; секреты и URL с credentials не попадают
ни в один артефакт.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from bear.domain.dto import IndexStats
from bear.domain.entities import Chunk
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ValidationError
from stand import runs
from stand.state import StandState, state_to_record

__all__ = [
    "build_report",
    "chunk_from_record",
    "chunk_record",
    "export_run",
    "index_distribution",
    "parent_distribution",
    "token_summary",
]


def chunk_record(chunk: Chunk) -> dict[str, Any]:
    """JSON-представление чанка для ``chunks.jsonl``."""

    return {
        "chunk_id": str(chunk.id),
        "document_id": str(chunk.document_id),
        "document_version": int(chunk.document_version),
        "sequence": int(chunk.sequence),
        "token_count": int(chunk.token_count),
        "block_type": chunk.block_type.value,
        "parent_id": chunk.parent_id,
        "parent_kind": chunk.parent_kind.value,
        "chunk_order": int(chunk.chunk_order),
        "breadcrumb": chunk.breadcrumb,
        "text": chunk.text,
        "text_for_embedding": chunk.text_for_embedding,
    }


def chunk_from_record(record: Mapping[str, Any]) -> Chunk:
    """Восстанавливает ``Chunk`` из строки ``chunks.jsonl``."""

    if not isinstance(record, Mapping):
        raise ValidationError("chunks.jsonl: ожидался объект")
    try:
        chunk_id = UUID(str(record.get("chunk_id")))
        document_id = UUID(str(record.get("document_id")))
    except (TypeError, ValueError) as exc:
        raise ValidationError("chunks.jsonl: некорректный UUID") from exc
    try:
        block_type = ContentBlockType(str(record.get("block_type", "text")))
        parent_kind = ParentKind(str(record.get("parent_kind", "none")))
    except ValueError as exc:
        raise ValidationError("chunks.jsonl: неизвестный block_type/parent_kind") from exc
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        document_version=int(record.get("document_version", 1) or 1),
        sequence=int(record.get("sequence", 0) or 0),
        text=str(record.get("text", "")),
        token_count=int(record.get("token_count", 0) or 0),
        text_for_embedding=(
            None
            if record.get("text_for_embedding") is None
            else str(record["text_for_embedding"])
        ),
        parent_id=(
            None if record.get("parent_id") is None else str(record["parent_id"])
        ),
        parent_kind=parent_kind,
        chunk_order=int(record.get("chunk_order", 0) or 0),
        breadcrumb=(
            None if record.get("breadcrumb") is None else str(record["breadcrumb"])
        ),
        block_type=block_type,
    )


def index_distribution(chunks: Sequence[Chunk]) -> dict[str, int]:
    """Число чанков по ``block_type`` (детерминированный порядок ключей)."""

    counts: dict[str, int] = {}
    for chunk in chunks:
        key = chunk.block_type.value
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def parent_distribution(chunks: Sequence[Chunk]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in chunks:
        key = chunk.parent_kind.value
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def token_summary(chunks: Sequence[Chunk]) -> dict[str, float | int | None]:
    tokens = [int(chunk.token_count) for chunk in chunks]
    if not tokens:
        return {"min": None, "median": None, "max": None, "total": 0}
    return {
        "min": min(tokens),
        "median": statistics.median(tokens),
        "max": max(tokens),
        "total": sum(tokens),
    }


def _table(rows: Sequence[tuple[str, Any]]) -> str:
    lines = ["| параметр | значение |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


def build_report(
    state: StandState,
    chunks: Sequence[Chunk] = (),
    *,
    config_payload: Mapping[str, Any] | None = None,
    stats: IndexStats | None = None,
    generated_at: str | None = None,
) -> str:
    """Markdown-отчёт прогона без секретов."""

    materialized = tuple(state.chunks if not chunks else chunks)
    index_stats = stats if stats is not None else state.index_stats
    moment = generated_at or datetime.now(UTC).isoformat(timespec="seconds")

    lines: list[str] = [
        f"# Прогон {state.run_id}",
        "",
        f"_Сформирован: {moment}_",
        "",
        "## Конфигурация",
        "",
        _table(
            [
                ("config_hash", state.config_hash),
                ("collection", state.collection),
                ("run_id", state.run_id),
                ("tenant_id", state.tenant_id),
                ("dense_model_id", state.config.dense_model_id),
                ("sparse_model_id", state.config.sparse_model_id),
                ("rerank_model_id", state.config.rerank_model_id or "—"),
                ("chunking_strategy", state.config.chunking_strategy),
                ("chunk_size", state.config.chunk_size),
                ("overlap", state.config.overlap),
                ("threshold", state.config.threshold if state.config.threshold is not None else "—"),
                ("sparse_top_terms", state.config.sparse_top_terms),
            ]
        ),
        "",
    ]

    if config_payload:
        safe_payload = runs.json_safe(runs.redact_secrets(dict(config_payload)))
        lines.extend(
            [
                "### Payload конфигурации (canonical JSON)",
                "",
                "```json",
                _json_block(safe_payload),
                "```",
                "",
            ]
        )

    document = state.document
    lines.extend(["## Документ", ""])
    if document is None:
        lines.append("_Документ не загружен._")
    else:
        lines.extend(
            [
                _table(
                    [
                        ("filename", document.filename),
                        ("document_id", document.document_id),
                        ("mime_type", document.mime_type or "—"),
                        ("size", document.size),
                        ("version", document.version),
                        ("checksum", document.checksum or "—"),
                        ("parsed_at", document.parsed_at or "—"),
                    ]
                )
            ]
        )
    lines.append("")

    lines.extend(["## Чанки", ""])
    if not materialized:
        lines.append("_Чанков нет._")
    else:
        summary = token_summary(materialized)
        lines.extend(
            [
                f"- всего: **{len(materialized)}**",
                "- по `block_type`: "
                + ", ".join(
                    f"`{name}`={count}" for name, count in index_distribution(materialized).items()
                ),
                "- по `parent_kind`: "
                + ", ".join(
                    f"`{name}`={count}" for name, count in parent_distribution(materialized).items()
                ),
                (
                    f"- токены: min={summary['min']}, median={summary['median']}, "
                    f"max={summary['max']}, total={summary['total']}"
                ),
            ]
        )
    lines.append("")

    lines.extend(["## Индекс", ""])
    if index_stats is None:
        lines.append("_Индекс не построен._")
    else:
        lines.extend(
            [
                _table(
                    [
                        ("collection", index_stats.collection),
                        ("points", index_stats.points),
                        ("dimension", index_stats.dimension),
                        ("sparse", "да" if index_stats.sparse else "нет"),
                        ("distance", index_stats.distance),
                        ("config_hash", index_stats.config_hash or "—"),
                    ]
                ),
                "",
                f"`stats.points == len(chunks)`: **{index_stats.points == len(materialized)}**",
            ]
        )
    lines.append("")

    lines.extend(["## Поиски", ""])
    if not state.history:
        lines.append("_Поисков ещё не было._")
    else:
        lines.extend(
            [
                "| # | query | top_k | results | total_ms |",
                "|---|---|---|---|---|",
            ]
        )
        for number, record in enumerate(state.history, start=1):
            total = record.timings.get("total_ms", "—")
            query = str(record.query).replace("|", "\\|")[:120]
            lines.append(
                f"| {number} | {query} | {record.top_k} | {record.result_count} | {total} |"
            )
    lines.append("")
    return "\n".join(lines)


def _json_block(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def export_run(
    state: StandState,
    *,
    chunks: Sequence[Chunk] | None = None,
    config_payload: Mapping[str, Any] | None = None,
    stats: IndexStats | None = None,
    runs_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Пишет run.json/document.md/chunks.jsonl/report.md и возвращает пути."""

    materialized = tuple(state.chunks if chunks is None else chunks)
    record = state_to_record(state)
    record["chunks_count"] = len(materialized)

    paths: dict[str, Path] = {
        "run": runs.save_run(record, runs_dir),
        "document": runs.write_document(
            state.run_id,
            state.document.markdown if state.document is not None else "",
            runs_dir,
        ),
        "chunks": runs.write_chunks(
            state.run_id,
            [chunk_record(chunk) for chunk in materialized],
            runs_dir,
        ),
        "report": runs.write_report(
            state.run_id,
            build_report(
                state,
                materialized,
                config_payload=config_payload,
                stats=stats,
            ),
            runs_dir,
        ),
    }
    return paths
