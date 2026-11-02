"""Отчёт целостности корпуса поверх артефактов чанкинга (REQ-3, AC-3).

Модуль — **обёртка**, а не вторая реализация метрик: из ``chunks/*.json`` и
Markdown восстанавливаются :class:`~rag_parser.core.entities.Chunk`, и для
каждой пары (документ, чанкер) вызывается
:func:`eval.metrics.integrity.compute_integrity`. Дублирования формул здесь
нет; ``IntegrityInput`` сам делает глубокую копию чанков, поэтому метрики не
зависят от последующих изменений артефакта.

Артефакты:

* ``integrity.csv`` — по строке на пару (документ, чанкер), поля строго по
  контракту E2-T3; текст документов в CSV не попадает;
* ``integrity_summary.json`` — ``aggregate_integrity`` по чанкеру и по
  (чанкер, формат) плюс число/список ``failed_documents`` и
  ``missing_artifacts`` (REQ-16: ошибки не маскируются нулями).

Формат документа берётся из ``meta.json`` E2-T2; документы со статусом
``failed``/``skipped`` в метрики не входят, но учитываются в
``failed_documents``. ``table_ratio`` — единственная метрика, которая может
быть больше 1: одна Markdown-таблица даёт много табличных чанков (xlsx-реестр
в корпусе — 1000). Остальные доли лежат в ``[0, 1]``.

Сеть, веса и Qdrant не используются; ``rag_parser/`` не изменяется.
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from eval.datasets.chunk import DEFAULT_CHUNKERS
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError, EvalDataError
from eval.io.jsonl import read_json, write_json
from eval.metrics.integrity import (
    IntegrityInput,
    IntegrityMetrics,
    aggregate_integrity,
    compute_integrity,
)
from rag_parser.core.entities import Chunk

__all__ = [
    "EMBEDDING_MAX_TOKENS",
    "INTEGRITY_CSV_FIELDS",
    "INTEGRITY_CSV_FILE",
    "INTEGRITY_SCHEMA_VERSION",
    "INTEGRITY_SUMMARY_FILE",
    "build_integrity_report",
    "chunk_from_record",
    "integrity_row",
]

#: Версия схемы ``integrity_summary.json``.
INTEGRITY_SCHEMA_VERSION: Final[int] = 1

#: Лимит эмбеддера для метрики переполнения (REQ-3 п.7).
EMBEDDING_MAX_TOKENS: Final[int] = 8192

INTEGRITY_CSV_FILE: Final[str] = "integrity.csv"
INTEGRITY_SUMMARY_FILE: Final[str] = "integrity_summary.json"

#: Поля ``integrity.csv`` строго по контракту E2-T3 (порядок важен).
INTEGRITY_CSV_FIELDS: Final[tuple[str, ...]] = (
    "document_id",
    "format",
    "chunker",
    "chunks_total",
    "text_coverage",
    "header_coverage",
    "parent_id_coverage",
    "header_parent_share",
    "empty_chunks_share",
    "duplicate_chunks_share",
    "chunk_tokens_p50",
    "chunk_tokens_p95",
    "overflow_share",
    "table_chunks",
    "markdown_tables",
    "table_ratio",
)

#: Доли, которые обязаны лежать в ``[0, 1]`` (``table_ratio`` — исключение).
UNIT_INTERVAL_FIELDS: Final[tuple[str, ...]] = (
    "text_coverage",
    "header_coverage",
    "parent_id_coverage",
    "header_parent_share",
    "empty_chunks_share",
    "duplicate_chunks_share",
    "overflow_share",
)

#: Каталог артефактов чанкинга внутри ``out_dir``.
CHUNKS_DIRNAME: Final[str] = "chunks"


def _atomic_write_text(path: Path, text: str) -> None:
    """Атомарная запись UTF-8 (``.tmp`` + ``os.replace``), как у JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
    except OSError as exc:
        raise EvalDataError(
            f"cannot create temporary file for {target.name!r}"
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(text.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except OSError as exc:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise EvalDataError(f"cannot write {target.name!r} atomically") from exc
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _optional_int(value: object, name: str) -> int | None:
    """Необязательное целое поле записи чанка."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalDataError(f"chunk field {name!r} must be int or null")
    return value


def chunk_from_record(record: Mapping[str, Any], *, document_id: str) -> Chunk:
    """Восстанавливает архитектурный ``Chunk`` из записи артефакта.

    Нужны только поля, которые читают метрики: ``text``, ``token_count`` и
    ``metadata`` (``parent_id``, ``chunk_order``, ``block_type``,
    ``breadcrumb``). ``id``/``sequence`` сохраняются для трассируемости.

    Args:
        record: элемент ``chunks[]`` из ``chunks/<id>.<chunker>.json``.
        document_id: строковый UUID документа.

    Returns:
        Новый :class:`Chunk` (входная запись не изменяется).

    Raises:
        EvalDataError: обязательное поле отсутствует или имеет неверный тип.
    """
    if not isinstance(record, Mapping):
        raise EvalDataError("chunk record must be an object")
    try:
        chunk_uuid = uuid.UUID(str(record["chunk_id"]))
        document_uuid = uuid.UUID(str(document_id))
    except (KeyError, ValueError, TypeError) as exc:
        raise EvalDataError("chunk record has invalid uuid") from exc
    text = record.get("text")
    if not isinstance(text, str):
        raise EvalDataError("chunk record is missing 'text'")
    token_count = _optional_int(record.get("token_count"), "token_count")
    sequence = _optional_int(record.get("sequence"), "sequence")
    if token_count is None or sequence is None:
        raise EvalDataError("chunk record is missing int fields")
    text_for_embedding = record.get("text_for_embedding")
    if text_for_embedding is not None and not isinstance(text_for_embedding, str):
        raise EvalDataError("chunk 'text_for_embedding' must be str or null")
    return Chunk(
        id=chunk_uuid,
        document_id=document_uuid,
        document_version=1,
        sequence=sequence,
        text=text,
        token_count=token_count,
        text_for_embedding=text_for_embedding,
        metadata={
            "parent_id": record.get("parent_id"),
            "chunk_order": record.get("chunk_order"),
            "block_type": record.get("block_type"),
            "breadcrumb": record.get("breadcrumb"),
        },
    )


def _row_from_metrics(
    document_id: str,
    format_name: str,
    chunker: str,
    metrics: IntegrityMetrics,
) -> dict[str, Any]:
    """Строка CSV в порядке :data:`INTEGRITY_CSV_FIELDS`."""
    return {
        "document_id": document_id,
        "format": format_name,
        "chunker": chunker,
        "chunks_total": metrics.chunks_total,
        "text_coverage": metrics.text_coverage,
        "header_coverage": metrics.header_coverage,
        "parent_id_coverage": metrics.parent_id_coverage,
        "header_parent_share": metrics.header_parent_share,
        "empty_chunks_share": metrics.empty_chunks_share,
        "duplicate_chunks_share": metrics.duplicate_chunks_share,
        "chunk_tokens_p50": metrics.chunk_tokens_p50,
        "chunk_tokens_p95": metrics.chunk_tokens_p95,
        "overflow_share": metrics.overflow_share,
        "table_chunks": metrics.table_chunks,
        "markdown_tables": metrics.markdown_tables,
        "table_ratio": metrics.table_ratio,
    }


def _metrics_from_artifact(
    markdown: str,
    artifact: object,
    *,
    document_id: str,
    embedding_max_tokens: int,
) -> IntegrityMetrics:
    """Восстанавливает чанки и считает метрики пары (документ, чанкер)."""
    if not isinstance(artifact, Mapping):
        raise EvalDataError("chunk artifact must be an object")
    records = artifact.get("chunks")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise EvalDataError("chunk artifact has no chunks list")
    chunks = tuple(
        chunk_from_record(record, document_id=document_id) for record in records
    )
    return compute_integrity(
        IntegrityInput(
            markdown=markdown,
            chunks=chunks,
            embedding_max_tokens=embedding_max_tokens,
        )
    )


def integrity_row(
    markdown: str,
    artifact: Mapping[str, Any],
    *,
    document_id: str,
    format_name: str,
    chunker: str,
    embedding_max_tokens: int = EMBEDDING_MAX_TOKENS,
) -> dict[str, Any]:
    """Метрики одной пары (документ, чанкер) → строка ``integrity.csv``.

    Args:
        markdown: Markdown документа (источник истины покрытия).
        artifact: разобранный ``chunks/<id>.<chunker>.json``.
        document_id: строковый UUID документа.
        format_name: формат документа (``pdf``, ``docx``, …).
        chunker: имя конфига чанкинга.
        embedding_max_tokens: лимит эмбеддера для ``overflow_share``.

    Returns:
        Новый словарь с полями :data:`INTEGRITY_CSV_FIELDS`.

    Raises:
        EvalDataError: артефакт не содержит ``chunks`` нужного вида.
    """
    metrics = _metrics_from_artifact(
        markdown,
        artifact,
        document_id=document_id,
        embedding_max_tokens=embedding_max_tokens,
    )
    return _row_from_metrics(document_id, format_name, chunker, metrics)


def _format_cell(name: str, value: object) -> str:
    """Строковое представление ячейки: целые как есть, доли — 6 знаков."""
    if isinstance(value, bool):  # pragma: no cover - таких полей нет
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Пишет ``integrity.csv`` с фиксированным заголовком и ``\\n``."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=INTEGRITY_CSV_FIELDS, lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                name: _format_cell(name, row[name])
                for name in INTEGRITY_CSV_FIELDS
            }
        )
    _atomic_write_text(path, buffer.getvalue())


def _read_meta(extracted: Path, document_id: str) -> dict[str, Any] | None:
    """``meta.json`` документа или ``None``."""
    path = extracted / f"{document_id}.meta.json"
    if not path.is_file():
        return None
    try:
        meta = read_json(path)
    except EvalDataError:
        return None
    return meta if isinstance(meta, dict) else None


def _read_markdown(extracted: Path, document_id: str) -> str | None:
    """Markdown документа или ``None`` (нет/не UTF-8/пусто)."""
    path = extracted / f"{document_id}.md"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return text if text.strip() else None


def _artifact_path(target: Path, document_id: str, chunker: str) -> Path:
    """Путь ``chunks/<document_id>.<chunker>.json``."""
    return Path(target) / CHUNKS_DIRNAME / f"{document_id}.{chunker}.json"


def build_integrity_report(
    extracted_dir: Path,
    out_dir: Path,
    manifest: Mapping[str, Any],
    *,
    chunkers: Sequence[str] | str = DEFAULT_CHUNKERS,
    embedding_max_tokens: int = EMBEDDING_MAX_TOKENS,
) -> dict[str, Any]:
    """Собирает ``integrity.csv`` и ``integrity_summary.json`` (REQ-3, AC-3).

    Args:
        extracted_dir: каталог ``extracted/`` с Markdown и ``meta.json``.
        out_dir: каталог артефактов; читает ``chunks/``, пишет оба отчёта.
        manifest: ``manifest.json`` (формат и порядок документов).
        chunkers: конфиги, для которых есть артефакты.
        embedding_max_tokens: лимит эмбеддера (по умолчанию 8192).

    Returns:
        Записанный ``integrity_summary.json`` как новый словарь.

    Raises:
        EvalDataError: манифест без ``documents``.
        EvalConfigError: пустой список чанкеров или невалидный лимит.
    """
    if not isinstance(manifest, Mapping):
        raise EvalDataError("manifest must be an object")
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    if not all(isinstance(record, Mapping) for record in documents):
        raise EvalDataError("manifest documents must be objects")
    documents = tuple(documents)

    if isinstance(chunkers, str):
        names = tuple(
            part.strip() for part in chunkers.split(",") if part.strip()
        )
    else:
        names = tuple(chunker for chunker in chunkers)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise EvalConfigError("chunkers must contain non-empty strings")
    if (
        isinstance(embedding_max_tokens, bool)
        or not isinstance(embedding_max_tokens, int)
        or embedding_max_tokens <= 0
    ):
        raise EvalConfigError("embedding_max_tokens must be a positive int")

    extracted = Path(extracted_dir)
    target = Path(out_dir)

    rows: list[dict[str, Any]] = []
    metrics_by_chunker: dict[str, list[IntegrityMetrics]] = {
        name: [] for name in names
    }
    metrics_by_chunker_format: dict[str, dict[str, list[IntegrityMetrics]]] = {
        name: {} for name in names
    }
    failed_by_format: dict[str, int] = {}
    failed_ids: list[str] = []
    missing_artifacts: list[dict[str, Any]] = []
    ok_documents = 0

    for record in documents:
        document_id = str(record.get("document_id") or "")
        if not document_id:
            raise EvalDataError("manifest document is missing 'document_id'")
        format_name = str(record.get("format") or "")
        meta = _read_meta(extracted, document_id)
        if meta is None or meta.get("status") != "ok":
            failed_ids.append(document_id)
            failed_by_format[format_name] = (
                failed_by_format.get(format_name, 0) + 1
            )
            continue
        markdown = _read_markdown(extracted, document_id)
        if markdown is None:
            missing_artifacts.append(
                {
                    "document_id": document_id,
                    "chunker": None,
                    "reason": "markdown_missing",
                }
            )
            continue
        ok_documents += 1
        for chunker in names:
            path = _artifact_path(target, document_id, chunker)
            if not path.is_file():
                missing_artifacts.append(
                    {
                        "document_id": document_id,
                        "chunker": chunker,
                        "reason": "chunk_artifact_missing",
                    }
                )
                continue
            try:
                artifact = read_json(path)
                metrics = _metrics_from_artifact(
                    markdown,
                    artifact,
                    document_id=document_id,
                    embedding_max_tokens=embedding_max_tokens,
                )
            except (EvalDataError, TypeError, ValueError) as exc:
                missing_artifacts.append(
                    {
                        "document_id": document_id,
                        "chunker": chunker,
                        "reason": f"invalid_artifact: {sanitize_message(exc)}",
                    }
                )
                continue
            rows.append(
                _row_from_metrics(document_id, format_name, chunker, metrics)
            )
            metrics_by_chunker[chunker].append(metrics)
            metrics_by_chunker_format[chunker].setdefault(
                format_name, []
            ).append(metrics)

    failed_total = len(failed_ids)
    summary: dict[str, Any] = {
        "schema_version": INTEGRITY_SCHEMA_VERSION,
        "embedding_max_tokens": embedding_max_tokens,
        "documents": ok_documents,
        "rows_total": len(rows),
        "failed_documents": failed_total,
        "failed_document_ids": sorted(failed_ids),
        "failed_by_format": dict(sorted(failed_by_format.items())),
        "missing_artifacts": missing_artifacts,
        "by_chunker": {
            chunker: aggregate_integrity(
                metrics_by_chunker[chunker], failed_documents=failed_total
            )
            for chunker in names
        },
        "by_chunker_format": {
            chunker: {
                format_name: aggregate_integrity(
                    metrics,
                    failed_documents=failed_by_format.get(format_name, 0),
                )
                for format_name, metrics in sorted(
                    metrics_by_chunker_format[chunker].items()
                )
            }
            for chunker in names
        },
    }

    _write_csv(target / INTEGRITY_CSV_FILE, rows)
    write_json(target / INTEGRITY_SUMMARY_FILE, summary)
    return summary
