"""Парсинг и чанкинг стенда поверх ``rag_parser`` (REQ-S3/S5).

Стенд не дублирует парсеры/чанкеры: используется ``get_parser`` →
``DedocParser`` → ``ParsedDocument`` → ``HybridRagChunker``. Ошибки
маппятся в человекочитаемые ``ValidationError`` без traceback.

Артефакты разбора (markdown, блоки, дерево) сохраняются рядом с прогоном
в ``stand/runs/<run_id>/parse.json``, чтобы вкладки Chunking переживали
переключение страниц и открытие прогона из Runs.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import UUID

from bear.domain.entities import Chunk
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ConfigurationError, ValidationError
from bear.infrastructure.chunking.rag_parser_strategy import RagParserChunkingStrategy
from stand.models import CHUNKING_STRATEGIES
from stand.state import StandConfig

__all__ = [
    "PARSE_FILE",
    "ChunkResult",
    "ParsedBundle",
    "bundle_from_record",
    "bundle_to_record",
    "chunk_document",
    "load_bundle",
    "parse_bytes",
    "parse_file",
    "save_bundle",
    "text_strategy_for",
]

PARSE_FILE = "parse.json"

_TEXT_STRATEGIES: dict[str, str] = {
    "fixed": "token",
    "sentence": "sentence",
    "semantic": "semantic",
    "recursive": "recursive",
}


@dataclass(frozen=True, slots=True)
class ParsedBundle:
    """Результат разбора: markdown + дерево + блоки + тайминг."""

    document_id: UUID
    filename: str
    markdown: str
    parsed: Any  # rag_parser.core.entities.ParsedDocument
    tree: Any | None  # rag_parser.core.interfaces.DocumentNode | None
    parse_ms: float
    metadata: Mapping[str, Any]

    @property
    def blocks_total(self) -> int:
        return len(getattr(self.parsed, "blocks", ()) or ())


@dataclass(frozen=True, slots=True)
class ChunkResult:
    chunks: tuple[Chunk, ...]
    duration_ms: float


def text_strategy_for(config: StandConfig) -> str | None:
    """``StandConfig.chunking_strategy`` → стратегия ``HybridRagChunker``."""

    name = str(config.chunking_strategy).strip().lower()
    if name == "none":
        return None
    if name not in _TEXT_STRATEGIES:
        raise ConfigurationError(
            f"метод чанкинга {name!r} не поддерживается; ожидается один из "
            + ", ".join(CHUNKING_STRATEGIES)
        )
    return _TEXT_STRATEGIES[name]


def _human_parse_error(exc: BaseException) -> str:
    name = type(exc).__name__
    if name == "UnsupportedFormatError":
        extension = getattr(exc, "extension", "") or ""
        return f"формат {extension!r} не поддерживается"
    if name == "FileTooLargeError":
        return "файл слишком большой для разбора"
    if name == "DocumentParseError":
        message = str(exc).strip()
        return f"ошибка разбора документа: {message}" if message else "ошибка разбора документа"
    message = str(exc).strip() or name
    return f"не удалось разобрать документ: {message}"


def parse_bytes(
    data: bytes,
    filename: str,
    *,
    document_id: UUID | None = None,
    mime_type: str | None = None,
) -> ParsedBundle:
    """Разбирает байты через ``rag_parser`` и возвращает ``ParsedBundle``.

    Временный файл создаётся в системном tmp и удаляется сразу после
    разбора; оригинал в MinIO/БД не пишется (REQ-S18).
    """

    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValidationError("файл пустой")
    name = Path(str(filename or "")).name
    if not name:
        raise ValidationError("не задано имя файла")

    from rag_parser.api.dependencies import get_parser
    from rag_parser.core.interfaces import DocumentError
    from rag_parser.parsers.result_mapper import map_parse_result_to_parsed_document

    started = time.perf_counter()
    try:
        parser = get_parser(name)
    except DocumentError as exc:
        raise ValidationError(_human_parse_error(exc)) from exc

    suffix = Path(name).suffix.lower()
    with tempfile.TemporaryDirectory(prefix="stand-parse-") as directory:
        path = Path(directory) / f"upload{suffix}"
        path.write_bytes(bytes(data))
        try:
            result = parser.parse(path)
        except DocumentError as exc:
            raise ValidationError(_human_parse_error(exc)) from exc

        parsed = map_parse_result_to_parsed_document(result)

    if document_id is not None:
        parsed = replace(parsed, document_id=document_id)

    metadata: dict[str, Any] = dict(getattr(parsed, "metadata", {}) or {})
    metadata.update(
        {
            "filename": name,
            "size": len(data),
            "mime_type": mime_type or mimetypes.guess_type(name)[0],
            "format": getattr(result, "format", ""),
        }
    )
    return ParsedBundle(
        document_id=parsed.document_id,
        filename=name,
        markdown=parsed.text,
        parsed=parsed,
        tree=getattr(result, "tree", None),
        parse_ms=(time.perf_counter() - started) * 1000.0,
        metadata=metadata,
    )


def parse_file(
    path: str | Path,
    *,
    document_id: UUID | None = None,
) -> ParsedBundle:
    """Удобная обёртка для локального файла (tests/acceptance)."""

    source = Path(path)
    return parse_bytes(
        source.read_bytes(),
        source.name,
        document_id=document_id,
        mime_type=mimetypes.guess_type(source.name)[0],
    )


def _single_chunk(parsed: Any) -> tuple[Chunk, ...]:
    """``chunking_strategy=none`` — документ одним чанком (без разбиения)."""

    text = str(getattr(parsed, "text", "") or "")
    if not text.strip():
        return ()
    from rag_parser.chunkers.base import count_tokens

    document_id = parsed.document_id
    return (
        Chunk(
            document_id=document_id,
            sequence=0,
            text=text,
            token_count=count_tokens(text),
            text_for_embedding=None,
            parent_id=f"doc_{document_id}",
            parent_kind=ParentKind.DOCUMENT,
            chunk_order=0,
            breadcrumb=None,
            block_type=ContentBlockType.TEXT,
            metadata={
                "block_type": "text",
                "parent_id": f"doc_{document_id}",
                "parent_kind": "document",
                "chunk_order": 0,
                "breadcrumb": None,
                "chunking_strategy": "none",
            },
        ),
    )


def _chunk(parsed: Any, config: StandConfig, document_version: int) -> tuple[Chunk, ...]:
    strategy = text_strategy_for(config)
    if strategy is None:
        return _single_chunk(parsed)

    from rag_parser.chunkers.hybrid import HybridRagChunker

    chunker = HybridRagChunker(
        text_strategy=strategy,  # type: ignore[arg-type]
        chunk_size=int(config.chunk_size),
        overlap=int(config.overlap),
        threshold=config.threshold,
    )
    wrapper = RagParserChunkingStrategy(chunker, document_version=document_version)
    # stand-страницы синхронные: собственного event loop в потоке нет.
    chunks = asyncio.run(
        wrapper.chunk(  # type: ignore[arg-type]
            parsed,
            {"document_version": int(document_version)},
        )
    )
    return tuple(chunks)


def chunk_document(
    parsed: Any,
    config: StandConfig,
    *,
    document_version: int = 1,
) -> ChunkResult:
    """Чанкинг ``ParsedDocument`` с выбранной стратегией и параметрами."""

    started = time.perf_counter()
    chunks = _chunk(parsed, config, int(document_version))
    return ChunkResult(
        chunks=chunks,
        duration_ms=(time.perf_counter() - started) * 1000.0,
    )


# ----------------------------------------------------------------------
# Артефакты разбора (stand/runs/<run_id>/parse.json)
# ----------------------------------------------------------------------


def bundle_to_record(bundle: ParsedBundle) -> dict[str, Any]:
    """JSON-совместимая копия bundle; входной объект не меняется."""

    blocks: list[dict[str, Any]] = []
    for block in getattr(bundle.parsed, "blocks", ()) or ():
        content = block.content
        blocks.append(
            {
                "type": getattr(block.type, "value", str(block.type)),
                "content": content if isinstance(content, str) else str(content),
                "position": int(block.position),
                "metadata": dict(block.metadata or {}),
            }
        )
    return {
        "schema_version": 1,
        "document_id": str(bundle.document_id),
        "filename": bundle.filename,
        "markdown": bundle.markdown,
        "metadata": dict(bundle.metadata),
        "parse_ms": float(bundle.parse_ms),
        "blocks": blocks,
        "tree": bundle.tree.to_dict() if bundle.tree is not None else None,
    }


def _tree_from_record(record: Any) -> Any | None:
    if not isinstance(record, Mapping):
        return None
    from rag_parser.core.interfaces import DocumentNode

    children = [
        child
        for child in (_tree_from_record(item) for item in record.get("children", ()) or ())
        if child is not None
    ]
    return DocumentNode(
        type=str(record.get("type", "")),
        level=int(record.get("level", 0) or 0),
        text=str(record.get("text", "")),
        children=children,
        metadata=dict(record.get("metadata") or {}),
    )


def bundle_from_record(record: Mapping[str, Any]) -> ParsedBundle:
    """Восстанавливает ``ParsedBundle`` из ``parse.json``."""

    from rag_parser.core.entities import ContentBlock, ContentBlockType, ParsedDocument

    if not isinstance(record, Mapping):
        raise ValidationError("parse.json: ожидался объект")
    try:
        document_id = UUID(str(record["document_id"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError("parse.json: некорректный document_id") from exc

    blocks: list[Any] = []
    for item in record.get("blocks", ()) or ():
        if not isinstance(item, Mapping):
            continue
        try:
            block_type = ContentBlockType(str(item.get("type", "text")))
        except ValueError:
            block_type = ContentBlockType.TEXT
        blocks.append(
            ContentBlock(
                type=block_type,
                content=str(item.get("content", "")),
                position=int(item.get("position", len(blocks))),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    parsed = ParsedDocument(
        document_id=document_id,
        text=str(record.get("markdown", "")),
        blocks=blocks,
        attachments=[],
        metadata=dict(record.get("metadata") or {}),
    )
    return ParsedBundle(
        document_id=document_id,
        filename=str(record.get("filename", "")),
        markdown=parsed.text,
        parsed=parsed,
        tree=_tree_from_record(record.get("tree")),
        parse_ms=float(record.get("parse_ms", 0.0) or 0.0),
        metadata=dict(parsed.metadata),
    )


def save_bundle(
    run_id: str,
    bundle: ParsedBundle,
    runs_dir: str | Path | None = None,
) -> Path:
    """Атомарно пишет ``parse.json`` в каталог прогона."""

    from stand.runs import run_path

    directory = run_path(run_id, runs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / PARSE_FILE
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(bundle_to_record(bundle), ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def load_bundle(
    run_id: str,
    runs_dir: str | Path | None = None,
) -> ParsedBundle | None:
    """Читает ``parse.json``; отсутствие файла — ``None``, битый — ошибка."""

    from stand.runs import run_path

    path = run_path(run_id, runs_dir) / PARSE_FILE
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError("parse.json прогона повреждён") from exc
    if not isinstance(record, Mapping):
        raise ValidationError("parse.json прогона повреждён")
    return bundle_from_record(record)
