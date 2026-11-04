"""Чанкинг корпуса двумя конфигами и детерминированные артефакты (REQ-2, B-E7).

Модуль превращает уже извлечённый Markdown (E2-T2) в чанки **продовым**
``HybridRagChunker.chunk_architectural``:

* по каждому документу манифеста со ``status == "ok"`` в ``meta.json``
  собирается :class:`~rag_parser.core.entities.ParsedDocument` с
  ``document_id`` из манифеста (``uuid5`` от sha256, B-E7) и
  ``metadata={"format", "source_sha256"}``;
* ``chunk_size=200``/``overlap=50`` фиксированы TECH-6;
* ``recursive`` и ``token`` — основные конфиги REQ-2 (``semantic`` — отдельная
  абляция REQ-20 и здесь запрещён).

**Детерминизм (B-E7).** Прод-чанкер выдаёт случайные ``uuid4`` для ``Chunk.id``
и маппер всегда подставляет ``parent_id = f"doc_{document_id}"``. Харнесс не
меняет ни чанкер, ни маппер: после чанкинга ``id`` заменяется через
:func:`dataclasses.replace` на
``uuid5(CHUNK_NAMESPACE, f"{document_id}:{chunker}:{sequence}")``. Остальные
поля (``text``, ``text_for_embedding``, ``parent_id``, ``chunk_order``,
``block_type``, ``breadcrumb``) переносятся без изменений.

**Артефакт** ``chunks/<document_id>.<chunker>.json`` содержит полный контракт
задачи E2-T3: ``document_id``, ``document_sha256`` (sha256 Markdown),
``chunker``, ``chunk_size``, ``overlap``, ``chunks_total``, ``chunks[]``,
``chunker_version``. ``token_count`` — BPE ``cl100k_base`` по raw-``text``
(та же функция, что у маппера).

**Warm-skip** сравнивает ``document_sha256`` и все параметры чанкинга: при
совпадении файл не перезаписывается (``--force`` переопределяет). Документы
``failed``/``skipped`` не чанкуются и попадают в ``failures.jsonl`` (REQ-16):
существующие записи E2-T2 сохраняются, новые получают ``stage="chunk"``.

Сеть, веса и Qdrant не используются; ``rag_parser/`` не изменяется.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from eval.config import CHUNKERS
from eval.datasets.extract import FAILURES_FILE, sanitize_message
from eval.errors import EvalConfigError, EvalDataError
from eval.io.jsonl import read_json, read_jsonl, write_json, write_jsonl
from rag_parser.core.entities import Chunk

__all__ = [
    "CHUNKER_VERSION",
    "CHUNK_NAMESPACE",
    "CHUNK_SCHEMA_VERSION",
    "CHUNK_SIZE",
    "DEFAULT_CHUNKERS",
    "OVERLAP",
    "artifact_from_chunks",
    "canonical_chunk_id",
    "canonicalize_chunks",
    "chunk_corpus",
]

#: Версия контракта артефакта ``chunks.json``.
CHUNK_SCHEMA_VERSION: Final[int] = 1

#: Версия чанкинга, участвующая в warm-skip и артефакте. Растёт при смене
#: способа сборки чанков (не параметров: они лежат отдельными полями).
CHUNKER_VERSION: Final[int] = 1

#: Параметры TECH-6: сравнимость конфигов и бюджет индексации.
CHUNK_SIZE: Final[int] = 200
OVERLAP: Final[int] = 50

#: Основные конфиги REQ-2. ``semantic`` — отдельная абляция (REQ-20).
DEFAULT_CHUNKERS: Final[tuple[str, ...]] = CHUNKERS

#: Замороженный namespace ``chunk_id`` (B-E7). Менять нельзя: от него зависят
#: точки Qdrant и журнал запросов между прогонами.
_CHUNK_NAMESPACE_NAME: Final[str] = "rag-eval-benchmark/chunks/v1"
CHUNK_NAMESPACE: Final[uuid.UUID] = uuid.uuid5(
    uuid.NAMESPACE_URL, _CHUNK_NAMESPACE_NAME
)

#: Каталог артефактов внутри ``out_dir``.
CHUNKS_DIRNAME: Final[str] = "chunks"

#: Поля чанка в артефакте — ровно контракт E2-T3.
CHUNK_RECORD_KEYS: Final[tuple[str, ...]] = (
    "chunk_id",
    "sequence",
    "text",
    "text_for_embedding",
    "token_count",
    "parent_id",
    "chunk_order",
    "block_type",
    "breadcrumb",
)


def canonical_chunk_id(document_id: str, chunker: str, sequence: int) -> uuid.UUID:
    """Детерминированный ``chunk_id`` для (document, chunker, sequence).

    Идентификатор не зависит от времени и от случайного ``uuid4`` чанкера:
    одинаковый вход в разных процессах даёт одинаковый UUID (B-E7).

    Args:
        document_id: строковый UUID документа из манифеста.
        chunker: имя конфига (``recursive``/``token``).
        sequence: глобальный порядковый номер чанка в документе.

    Returns:
        ``uuid5(CHUNK_NAMESPACE, f"{document_id}:{chunker}:{sequence}")``.

    Raises:
        TypeError: аргументы не ``str``/``int`` (bool не считается int).
    """
    if not isinstance(document_id, str):
        raise TypeError(
            f"document_id must be str; got {type(document_id).__name__}"
        )
    if not isinstance(chunker, str):
        raise TypeError(f"chunker must be str; got {type(chunker).__name__}")
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        raise TypeError(
            f"sequence must be int; got {type(sequence).__name__}"
        )
    if sequence < 0:
        raise ValueError(f"sequence must be non-negative; got {sequence}")
    return uuid.uuid5(
        CHUNK_NAMESPACE, f"{document_id}:{chunker}:{sequence}"
    )


def canonicalize_chunks(
    chunks: Sequence[Chunk], *, document_id: str, chunker: str
) -> tuple[Chunk, ...]:
    """Заменяет случайные ``Chunk.id`` на детерминированные (B-E7).

    Входные чанки не мутируются: каждый возвращается новым объектом через
    :func:`dataclasses.replace` (AGENTS.md п.7). Остальные поля не меняются.

    Args:
        chunks: чанки из ``HybridRagChunker.chunk_architectural``.
        document_id: строковый UUID документа.
        chunker: имя конфига чанкинга.

    Returns:
        Новый кортеж чанков с каноническими ``id`` в исходном порядке.
    """
    return tuple(
        replace(
            chunk,
            id=canonical_chunk_id(document_id, chunker, chunk.sequence),
        )
        for chunk in chunks
    )


def _bpe_token_count(text: str) -> int:
    """BPE ``cl100k_base`` по raw-тексту — та же функция, что у маппера.

    Импорт ленивый: модуль чанкинга импортируется без BPE/чанкеров, пока не
    вызван сам чанкинг (TECH-4).
    """
    from rag_parser.chunkers.base import count_tokens

    return count_tokens(text)


def _record_from_chunk(chunk: Chunk) -> dict[str, Any]:
    """Одна запись ``chunks[]`` — ровно ключи :data:`CHUNK_RECORD_KEYS`."""
    metadata = chunk.metadata if isinstance(chunk.metadata, Mapping) else {}
    token_count = _bpe_token_count(chunk.text)
    if token_count != chunk.token_count:
        # Контракт «token_count = BPE по text» важнее молчаливого расхождения
        # с маппером: артефакт не должен содержать два разных числа.
        raise EvalDataError(
            "chunk token_count differs from BPE(text) at "
            f"sequence {chunk.sequence}"
        )
    return {
        "chunk_id": str(chunk.id),
        "sequence": chunk.sequence,
        "text": chunk.text,
        "text_for_embedding": chunk.text_for_embedding,
        "token_count": token_count,
        "parent_id": metadata.get("parent_id"),
        "chunk_order": metadata.get("chunk_order"),
        "block_type": metadata.get("block_type"),
        "breadcrumb": metadata.get("breadcrumb"),
    }


def artifact_from_chunks(
    chunks: Sequence[Chunk],
    *,
    document_id: str,
    document_sha256: str,
    chunker: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    chunker_version: int = CHUNKER_VERSION,
) -> dict[str, Any]:
    """Собирает ``chunks/<id>.<chunker>.json`` по контракту задачи E2-T3.

    Args:
        chunks: канонизированные чанки документа (``id`` уже детерминированы).
        document_id: строковый UUID документа.
        document_sha256: sha256 Markdown документа.
        chunker: имя конфига.
        chunk_size: размер текстового чанка (TECH-6).
        overlap: перекрытие (TECH-6).
        chunker_version: версия сборщика (``2`` — semantic-маппинг по
            оффсетам, E5-T2); по умолчанию контракт E2.

    Returns:
        Новый словарь артефакта; входные чанки только читаются.

    Raises:
        EvalDataError: ``token_count`` чанка не совпадает с BPE по ``text``.
    """
    records = [_record_from_chunk(chunk) for chunk in chunks]
    return {
        "document_id": document_id,
        "document_sha256": document_sha256,
        "chunker": chunker,
        "chunk_size": int(chunk_size),
        "overlap": int(overlap),
        "chunks_total": len(records),
        "chunks": records,
        "chunker_version": int(chunker_version),
    }


def _sha256_text(text: str) -> str:
    """SHA-256 UTF-8-текста Markdown."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_meta(extracted: Path, document_id: str) -> dict[str, Any] | None:
    """``meta.json`` документа или ``None`` (нет/битый/не объект)."""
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


def _artifact_matches(
    artifact: object,
    *,
    document_id: str,
    document_sha256: str,
    chunker: str,
    chunk_size: int,
    overlap: int,
) -> bool:
    """Warm-skip: артефакт есть и совпадает по sha256 + параметрам."""
    if not isinstance(artifact, Mapping):
        return False
    chunks = artifact.get("chunks")
    return (
        artifact.get("document_id") == document_id
        and artifact.get("document_sha256") == document_sha256
        and artifact.get("chunker") == chunker
        and artifact.get("chunk_size") == chunk_size
        and artifact.get("overlap") == overlap
        and artifact.get("chunker_version") == CHUNKER_VERSION
        and isinstance(chunks, list)
        and artifact.get("chunks_total") == len(chunks)
    )


def _failure(
    *,
    document_id: str,
    path: object,
    format_name: object,
    status: str,
    error_type: str,
    message: str,
) -> dict[str, Any]:
    """Запись ``failures.jsonl`` стадии чанкинга."""
    return {
        "document_id": document_id,
        "path": path,
        "format": format_name,
        "status": status,
        "error_type": error_type,
        "message": sanitize_message(message),
        "stage": "chunk",
    }


def _merge_failures(
    existing: Sequence[Mapping[str, Any]], new_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Объединяет записи E2-T2 и E2-T3 без дублей по ``document_id``.

    Запись извлечения (E2-T2) считается первичной: чанкинг не переписывает
    причину падения парсера. Сортировка детерминирована (``path``,
    ``document_id``).
    """
    merged: dict[str, dict[str, Any]] = {}
    for row in existing:
        if not isinstance(row, Mapping):
            continue
        document_id = row.get("document_id")
        if isinstance(document_id, str) and document_id:
            merged.setdefault(document_id, dict(row))
    for row in new_rows:
        document_id = row.get("document_id")
        if isinstance(document_id, str) and document_id:
            merged.setdefault(document_id, dict(row))
    return sorted(
        merged.values(),
        key=lambda row: (str(row.get("path")), str(row.get("document_id"))),
    )


def _normalize_chunkers(
    chunkers: Sequence[str] | str,
) -> tuple[str, ...]:
    """Проверяет конфиги: только основные REQ-2, без дублей."""
    if isinstance(chunkers, str):
        items = [part.strip() for part in chunkers.split(",") if part.strip()]
    else:
        if isinstance(chunkers, (bytes, bytearray)):
            raise EvalConfigError("chunkers must be a collection of names")
        items = []
        for value in chunkers:
            if not isinstance(value, str) or not value.strip():
                raise EvalConfigError("chunkers must contain non-empty strings")
            items.append(value.strip())
    if not items:
        raise EvalConfigError("chunkers must not be empty")
    ordered: list[str] = []
    for name in items:
        if name not in DEFAULT_CHUNKERS:
            raise EvalConfigError(
                f"unsupported chunker {name!r}; expected one of "
                f"{', '.join(DEFAULT_CHUNKERS)}"
            )
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def chunk_corpus(
    extracted_dir: Path,
    manifest: Mapping[str, Any],
    out_dir: Path,
    *,
    chunkers: Sequence[str] | str = DEFAULT_CHUNKERS,
    force: bool = False,
    document_version: int = 1,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> dict[str, Any]:
    """Чанкует корпус двумя конфигами и пишет ``chunks/*.json`` (REQ-2, B-E7).

    Args:
        extracted_dir: каталог ``extracted/`` с ``<id>.md`` и ``<id>.meta.json``.
        manifest: ``manifest.json`` (``documents`` обязателен).
        out_dir: каталог артефактов; ``chunks/`` и ``failures.jsonl`` пишутся
            сюда.
        chunkers: конфиги (``recursive``/``token``); строка с запятыми тоже
            принимается.
        force: пересчитать даже при совпадении sha256 и параметров.
        document_version: версия документа в чанках (по умолчанию 1).
        chunk_size: размер текстового чанка (TECH-6).
        overlap: перекрытие (TECH-6).

    Returns:
        Сводка: счётчики ``ok/failed/skipped/warm_skipped``, ``chunks_total``
        по чанкерам и форматам, список ``failures``, ``duration_ms``.

    Raises:
        EvalDataError: манифест не содержит ``documents``.
        EvalConfigError: неизвестный чанкер или невалидные параметры.
    """
    if not isinstance(manifest, Mapping):
        raise EvalDataError("manifest must be an object")
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    if not all(isinstance(record, Mapping) for record in documents):
        raise EvalDataError("manifest documents must be objects")
    documents = tuple(documents)
    names = _normalize_chunkers(chunkers)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise EvalConfigError("chunk_size must be a positive int")
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or not 0 <= overlap < chunk_size
    ):
        raise EvalConfigError("overlap must be an int in [0, chunk_size)")

    extracted = Path(extracted_dir)
    target = Path(out_dir)
    (target / CHUNKS_DIRNAME).mkdir(parents=True, exist_ok=True)
    try:
        existing_failures = read_jsonl(target / FAILURES_FILE)
    except EvalDataError:
        existing_failures = ()

    started = time.perf_counter()
    new_failures: list[dict[str, Any]] = []
    counters: dict[str, int] = {
        "ok": 0,
        "failed": 0,
        "skipped": 0,
        "warm_skipped": 0,
    }
    totals: dict[str, dict[str, int]] = {
        name: {"documents": 0, "chunks_total": 0, "written": 0, "warm_skipped": 0}
        for name in names
    }
    by_format: dict[str, dict[str, Any]] = {}
    processed = 0

    for record in documents:
        document_id = str(record.get("document_id") or "")
        path_value = record.get("path")
        format_value = record.get("format")
        if not document_id:
            raise EvalDataError("manifest document is missing 'document_id'")
        format_name = str(format_value or "")
        processed += 1
        format_counts = by_format.setdefault(
            format_name,
            {
                "documents": 0,
                "chunks": {name: 0 for name in names},
            },
        )

        meta = _read_meta(extracted, document_id)
        if meta is None:
            counters["failed"] += 1
            new_failures.append(
                _failure(
                    document_id=document_id,
                    path=path_value,
                    format_name=format_value,
                    status="failed",
                    error_type="extract_missing",
                    message="extracted meta.json not found",
                )
            )
            continue
        status = meta.get("status")
        if status != "ok":
            if status == "skipped":
                counters["skipped"] += 1
            else:
                counters["failed"] += 1
            new_failures.append(
                _failure(
                    document_id=document_id,
                    path=meta.get("path", path_value),
                    format_name=meta.get("format", format_value),
                    status=str(status or "failed"),
                    error_type=str(meta.get("error_type") or "unknown"),
                    message=str(meta.get("error_message") or "extraction failed"),
                )
            )
            continue

        markdown = _read_markdown(extracted, document_id)
        if markdown is None:
            counters["failed"] += 1
            new_failures.append(
                _failure(
                    document_id=document_id,
                    path=path_value,
                    format_name=format_value,
                    status="failed",
                    error_type="extracted_markdown_missing",
                    message="extracted Markdown is missing or empty",
                )
            )
            continue

        document_sha256 = _sha256_text(markdown)
        declared_sha256 = meta.get("markdown_sha256")
        if isinstance(declared_sha256, str) and declared_sha256 != document_sha256:
            counters["failed"] += 1
            new_failures.append(
                _failure(
                    document_id=document_id,
                    path=path_value,
                    format_name=format_value,
                    status="failed",
                    error_type="markdown_sha256_mismatch",
                    message="extracted Markdown differs from meta.json",
                )
            )
            continue

        format_counts["documents"] += 1
        document_failed = False
        for chunker in names:
            artifact_path = _artifact_path(target, document_id, chunker)
            if not force and artifact_path.is_file():
                try:
                    cached = read_json(artifact_path)
                except EvalDataError:
                    cached = None
                if _artifact_matches(
                    cached,
                    document_id=document_id,
                    document_sha256=document_sha256,
                    chunker=chunker,
                    chunk_size=chunk_size,
                    overlap=overlap,
                ):
                    counters["warm_skipped"] += 1
                    totals[chunker]["warm_skipped"] += 1
                    totals[chunker]["documents"] += 1
                    totals[chunker]["chunks_total"] += int(
                        cached.get("chunks_total") or 0
                    )
                    format_counts["chunks"][chunker] += int(
                        cached.get("chunks_total") or 0
                    )
                    continue

            try:
                artifact = _chunk_document(
                    markdown,
                    document_id=document_id,
                    document_sha256=document_sha256,
                    format_name=format_name,
                    chunker=chunker,
                    document_version=document_version,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
                write_json(artifact_path, artifact)
            except Exception as exc:  # REQ-16: один документ не валит прогон
                document_failed = True
                new_failures.append(
                    _failure(
                        document_id=document_id,
                        path=path_value,
                        format_name=format_value,
                        status="failed",
                        error_type="chunk_error",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            totals[chunker]["documents"] += 1
            totals[chunker]["chunks_total"] += artifact["chunks_total"]
            totals[chunker]["written"] += 1
            format_counts["chunks"][chunker] += artifact["chunks_total"]

        if document_failed:
            counters["failed"] += 1
        else:
            counters["ok"] += 1

    failures = _merge_failures(existing_failures, new_failures)
    write_jsonl(target / FAILURES_FILE, failures)
    duration_ms = int(round((time.perf_counter() - started) * 1000))
    return {
        "schema_version": CHUNK_SCHEMA_VERSION,
        "documents": processed,
        "ok": counters["ok"],
        "failed": counters["failed"],
        "skipped": counters["skipped"],
        "warm_skipped": counters["warm_skipped"],
        "chunkers": list(names),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunks_total": {
            name: totals[name]["chunks_total"] for name in names
        },
        "by_chunker": {
            name: dict(totals[name]) for name in names
        },
        "by_format": {
            name: {
                "documents": counts["documents"],
                "chunks": dict(counts["chunks"]),
            }
            for name, counts in sorted(by_format.items())
        },
        "failures": new_failures,
        "duration_ms": duration_ms,
    }


def _chunk_document(
    markdown: str,
    *,
    document_id: str,
    document_sha256: str,
    format_name: str,
    chunker: str,
    document_version: int,
    chunk_size: int,
    overlap: int,
) -> dict[str, Any]:
    """Один документ × один чанкер → артефакт с каноническими ``id``."""
    from eval.datasets.load import chunk_markdown

    chunks = chunk_markdown(
        markdown,
        document_id,
        chunker=chunker,
        chunk_size=chunk_size,
        overlap=overlap,
        document_version=document_version,
        metadata={"format": format_name, "source_sha256": document_sha256},
    )
    canonical = canonicalize_chunks(
        chunks, document_id=document_id, chunker=chunker
    )
    return artifact_from_chunks(
        canonical,
        document_id=document_id,
        document_sha256=document_sha256,
        chunker=chunker,
        chunk_size=chunk_size,
        overlap=overlap,
    )
