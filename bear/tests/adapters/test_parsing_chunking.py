"""Адаптеры rag_parser: parse и chunking (REQ-B4)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bear.domain.entities import Document, ParsedDocument
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ConfigurationError, ValidationError
from bear.infrastructure.chunking.rag_parser_strategy import (
    ChunkingStrategyFactory,
    RagParserChunkingStrategy,
)
from bear.infrastructure.parsing.rag_parser_adapter import RagParserDocumentParser


class _FakeParser:
    def __init__(self, result) -> None:
        self._result = result

    def parse(self, path):
        assert path.exists()
        return self._result


def test_parser_adapter_maps_tree_and_uses_bear_document_id(monkeypatch) -> None:
    from rag_parser.core.interfaces import DocumentNode, ParseResult

    tree = DocumentNode(type="document", level=0, text="")
    header = DocumentNode(type="header", level=1, text="Раздел")
    paragraph = DocumentNode(type="paragraph", level=0, text="Текст")
    table = DocumentNode(type="table", level=0, text="| a | b |\n|---|---|\n| 1 | 2 |")
    header.children = [paragraph, table]
    tree.children = [header]
    result = ParseResult(
        document_id=uuid4().hex,
        filename="doc.docx",
        format="docx",
        markdown="# Раздел\n\nТекст",
        tree=tree,
        metadata={"pages": 1},
    )
    monkeypatch.setattr(
        "rag_parser.api.dependencies.get_parser",
        lambda filename: _FakeParser(result),
    )
    document = Document(
        tenant_id=uuid4(),
        space_id=uuid4(),
        filename="doc.docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    async def scenario() -> None:
        parsed = await RagParserDocumentParser().parse(document, b"payload")
        assert parsed.document_id == document.id
        assert parsed.text == "# Раздел\n\nТекст"
        assert [block.type for block in parsed.blocks] == [
            ContentBlockType.TEXT,
            ContentBlockType.TABLE,
        ]
        assert parsed.metadata["filename"] == "doc.docx"
        assert parsed.attachments == ()

    asyncio.run(scenario())


def test_parser_adapter_rejects_empty_payload() -> None:
    async def scenario() -> None:
        document = Document(tenant_id=uuid4(), space_id=uuid4(), filename="a.txt")
        with pytest.raises(ValidationError):
            await RagParserDocumentParser().parse(document, b"")

    asyncio.run(scenario())


class _FakeChunker:
    def __init__(self) -> None:
        self.calls: list[tuple[object, int]] = []

    def chunk_architectural(self, parsed, version):
        self.calls.append((parsed, version))
        return [
            SimpleNamespace(
                id=uuid4(),
                document_id=parsed.document_id,
                document_version=version,
                sequence=0,
                text="raw",
                token_count=3,
                text_for_embedding="enriched",
                metadata={
                    "parent_kind": "section",
                    "parent_id": "h_1",
                    "chunk_order": 2,
                    "block_type": "table",
                    "breadcrumb": "Раздел",
                },
            )
        ]


def test_chunking_maps_parent_kind_and_order() -> None:
    parsed = ParsedDocument(document_id=uuid4())
    chunker = _FakeChunker()

    async def scenario() -> None:
        chunks = await RagParserChunkingStrategy(chunker).chunk(
            parsed, {"document_version": 4}
        )
        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk.document_id == parsed.document_id
        assert chunk.document_version == 4
        assert chunk.parent_kind is ParentKind.SECTION
        assert chunk.parent_id == "h_1"
        assert chunk.chunk_order == 2
        assert chunk.block_type is ContentBlockType.TABLE
        assert chunk.breadcrumb == "Раздел"
        assert chunk.text_for_embedding == "enriched"

    asyncio.run(scenario())
    assert chunker.calls[0][1] == 4


def test_chunking_factory_rejects_unknown_strategy() -> None:
    with pytest.raises(ConfigurationError):
        ChunkingStrategyFactory().create("paragraph")


def test_chunking_factory_validates_overlap() -> None:
    with pytest.raises(ConfigurationError):
        ChunkingStrategyFactory().create(
            "token", {"chunk_size": 10, "overlap": 10}
        )


def test_chunking_factory_creates_requested_strategy() -> None:
    strategy = ChunkingStrategyFactory().create(
        "token", {"chunk_size": 32, "overlap": 4}
    )
    assert isinstance(strategy, RagParserChunkingStrategy)
