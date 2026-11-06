"""Паритет парсинга/чанкинга стенда с прямым вызовом rag_parser (AC-1/AC-2)."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from bear.domain.errors import ValidationError
from stand import pipeline
from stand.state import StandConfig

INPUT = Path(__file__).resolve().parents[2] / "input"
DOCX = INPUT / "gost_report.docx"
XLSX = INPUT / "Реестр_1000_запросов.xlsx"


def _config(strategy: str = "recursive") -> StandConfig:
    return StandConfig(
        dense_model_id="dense-ok",
        sparse_model_id="sparse-ok",
        rerank_model_id=None,
        chunking_strategy=strategy,
        chunk_size=200,
        overlap=50,
    )


pytestmark = pytest.mark.skipif(
    not DOCX.is_file() or not XLSX.is_file(),
    reason="input/gost_report.docx или input/Реестр_1000_запросов.xlsx отсутствуют",
)


def test_docx_chunk_count_matches_direct_hybrid_chunker():
    from rag_parser.api.dependencies import get_parser
    from rag_parser.chunkers.hybrid import HybridRagChunker
    from rag_parser.parsers.result_mapper import map_parse_result_to_parsed_document

    bundle = pipeline.parse_file(DOCX, document_id=uuid4())
    result = pipeline.chunk_document(bundle.parsed, _config())

    direct_parsed = map_parse_result_to_parsed_document(
        get_parser(DOCX.name).parse(DOCX)
    )
    direct = HybridRagChunker(
        text_strategy="recursive", chunk_size=200, overlap=50
    ).chunk_architectural(direct_parsed)

    assert len(result.chunks) == len(direct) > 0
    assert [chunk.text for chunk in result.chunks] == [chunk.text for chunk in direct]
    assert [chunk.sequence for chunk in result.chunks] == [
        chunk.sequence for chunk in direct
    ]
    assert [chunk.metadata["block_type"] for chunk in result.chunks] == [
        chunk.metadata["block_type"] for chunk in direct
    ]
    assert all(chunk.id for chunk in result.chunks)


def test_xlsx_table_chunks_are_markdown_plus_natural_language():
    bundle = pipeline.parse_file(XLSX, document_id=uuid4())
    result = pipeline.chunk_document(bundle.parsed, _config())

    tables = [
        chunk for chunk in result.chunks if chunk.block_type.value == "table"
    ]
    assert tables
    assert len(tables) == len(result.chunks)

    for chunk in tables[:20]:
        assert chunk.text.startswith("|")
        assert chunk.text_for_embedding
        assert chunk.text_for_embedding != chunk.text
        lines = [line for line in chunk.text.splitlines() if line.strip()]
        separators = [line for line in lines if set(line.strip()) <= set("|-: ")]
        data_rows = [line for line in lines if line not in separators]
        # header + ровно одна строка данных
        assert len(data_rows) == 2
        assert len(separators) == 1


def test_none_strategy_produces_single_chunk_without_parser():
    from rag_parser.core.entities import ParsedDocument

    parsed = ParsedDocument(
        document_id=uuid4(),
        text="Первый абзац.\n\nВторой абзац.",
        blocks=[],
        attachments=[],
        metadata={},
    )
    result = pipeline.chunk_document(parsed, _config("none"))
    assert len(result.chunks) == 1
    chunk = result.chunks[0]
    assert chunk.sequence == 0
    assert chunk.text == parsed.text
    assert chunk.parent_kind.value == "document"
    assert chunk.parent_id == f"doc_{parsed.document_id}"


def test_empty_upload_is_rejected():
    with pytest.raises(ValidationError):
        pipeline.parse_bytes(b"", "doc.docx")


def test_unsupported_format_message_is_human_readable():
    with pytest.raises(ValidationError) as error:
        pipeline.parse_bytes(b"data", "file.unknown")
    assert "не поддерживается" in str(error.value)
    assert "Traceback" not in str(error.value)


def test_bundle_roundtrip_keeps_tree_blocks_and_markdown(tmp_path):
    run_id = str(uuid4())
    bundle = pipeline.parse_file(DOCX, document_id=uuid4())
    path = pipeline.save_bundle(run_id, bundle, tmp_path)
    assert path.is_file()

    restored = pipeline.load_bundle(run_id, tmp_path)
    assert restored is not None
    assert restored.document_id == bundle.document_id
    assert restored.markdown == bundle.markdown
    assert restored.blocks_total == bundle.blocks_total
    assert restored.tree is not None and restored.tree.type == "document"
    assert restored.metadata["filename"] == DOCX.name
