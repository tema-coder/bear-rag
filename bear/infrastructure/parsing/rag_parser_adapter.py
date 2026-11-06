"""``DocumentParser`` поверх ``rag_parser`` (REQ-B1/B4).

Синхронный парсер вызывается через ``asyncio.to_thread``. Временный файл
создаётся в системном tmp и удаляется в ``finally``; ``ParsedDocument``
получает id BEAR-документа, а не случайный id парсера.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from bear.domain.entities import ContentBlock, Document, ParsedDocument
from bear.domain.enums import ContentBlockType
from bear.domain.errors import ValidationError

__all__ = ["RagParserDocumentParser"]


class RagParserDocumentParser:
    """Адаптер порта ``DocumentParser``."""

    async def parse(self, document: Document, data: bytes) -> ParsedDocument:
        if not data:
            raise ValidationError("document is empty")
        suffix = Path(document.filename).suffix.lower() or ".bin"
        path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="bear-parse-", suffix=suffix, delete=False
            ) as handle:
                handle.write(bytes(data))
                path = Path(handle.name)
            parsed = await asyncio.to_thread(self._parse_file, path)
        finally:
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

        blocks = tuple(
            ContentBlock(
                type=_block_type(block.type),
                content=block.content,
                position=int(block.position),
                metadata=dict(block.metadata or {}),
            )
            for block in parsed.blocks
        )
        metadata = dict(parsed.metadata)
        metadata["filename"] = document.filename
        metadata["mime_type"] = document.mime_type
        return ParsedDocument(
            document_id=document.id,
            text=parsed.text,
            blocks=blocks,
            attachments=(),
            metadata=metadata,
        )

    @staticmethod
    def _parse_file(path: Path):
        from rag_parser.api.dependencies import get_parser
        from rag_parser.core.interfaces import DocumentError
        from rag_parser.parsers.result_mapper import (
            map_parse_result_to_parsed_document,
        )

        try:
            parser = get_parser(path.name)
            result = parser.parse(path)
        except DocumentError as exc:
            raise ValidationError("document parsing failed") from exc
        return map_parse_result_to_parsed_document(result)


def _block_type(value) -> ContentBlockType:
    raw = getattr(value, "value", value)
    try:
        return ContentBlockType(str(raw))
    except ValueError as exc:
        raise ValidationError("parser returned an unknown content block type") from exc
