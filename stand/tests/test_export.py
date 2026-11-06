"""Экспорт прогона: run.json/chunks.jsonl/report.md валидны и без секретов (AC-4)."""

from __future__ import annotations

import json
from uuid import uuid4

from bear.domain.dto import IndexStats
from bear.domain.enums import ContentBlockType, ParentKind
from stand import export, runs
from stand.state import (
    SearchRecord,
    StandDocument,
    append_history,
    create_state,
    mark_indexed,
    with_chunks,
    with_document,
)


def _state(manifest, config, chunk_factory):
    state = create_state(config, manifest)
    document = StandDocument(
        document_id=uuid4(),
        filename="gost_report.docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        size=1024,
        checksum="abc123",
        markdown="# ГОСТ\n\nТекст документа.",
    )
    chunks = [
        chunk_factory(1, text="Первый абзац", document_id=document.document_id),
        chunk_factory(
            2,
            text="| a | b |\n|---|---|\n| 1 | 2 |",
            text_for_embedding="a: 1, b: 2",
            block_type=ContentBlockType.TABLE,
            document_id=document.document_id,
            chunk_order=1,
        ),
    ]
    state = with_document(state, document)
    state = with_chunks(state, chunks)
    state = mark_indexed(
        state,
        IndexStats(
            collection=state.collection,
            points=len(chunks),
            dimension=64,
            sparse=True,
            config_hash=state.config_hash,
        ),
    )
    return append_history(
        state,
        SearchRecord(
            query="таблица",
            result_count=1,
            timings={"total_ms": 12.5},
            top_chunk_ids=(str(chunks[1].id),),
        ),
    )


def test_export_writes_valid_artifacts(tmp_path, manifest, config, chunk_factory):
    state = _state(manifest, config, chunk_factory)
    paths = export.export_run(
        state,
        config_payload={"schema_version": 1, "api_key": "supersecret", "dense": {"id": "dense-ok"}},
        runs_dir=tmp_path,
    )

    record = json.loads(paths["run"].read_text(encoding="utf-8"))
    assert record["run_id"] == state.run_id
    assert record["config_hash"] == state.config_hash
    assert record["chunks_count"] == 2
    assert record["index"]["points"] == 2
    assert "supersecret" not in paths["run"].read_text(encoding="utf-8")

    chunk_lines = paths["chunks"].read_text(encoding="utf-8").splitlines()
    assert len(chunk_lines) == 2
    records = [json.loads(line) for line in chunk_lines]
    assert {item["block_type"] for item in records} == {"text", "table"}
    assert all(item["chunk_id"] for item in records)
    assert records[1]["text_for_embedding"] == "a: 1, b: 2"

    report = paths["report"].read_text(encoding="utf-8")
    assert state.config_hash in report
    assert state.collection in report
    assert "stats.points == len(chunks)`: **True**" in report
    assert "supersecret" not in report
    assert "api_key" not in report

    assert paths["document"].read_text(encoding="utf-8") == state.document.markdown
    assert runs.read_chunks(state.run_id, tmp_path) == tuple(records)
    assert runs.read_report(state.run_id, tmp_path) == report


def test_chunk_record_roundtrip(chunk_factory):
    chunk = chunk_factory(
        3,
        text="| x | y |",
        text_for_embedding="x: 1, y: 2",
        block_type=ContentBlockType.TABLE,
        parent_id="h_2",
        breadcrumb="Раздел > Таблица",
    )
    restored = export.chunk_from_record(export.chunk_record(chunk))
    assert restored.id == chunk.id
    assert restored.document_id == chunk.document_id
    assert restored.sequence == chunk.sequence
    assert restored.text == chunk.text
    assert restored.text_for_embedding == chunk.text_for_embedding
    assert restored.block_type is ContentBlockType.TABLE
    assert restored.parent_id == "h_2"
    assert restored.parent_kind == chunk.parent_kind
    assert restored.chunk_order == chunk.chunk_order
    assert restored.breadcrumb == "Раздел > Таблица"
    assert restored.token_count == chunk.token_count


def test_index_and_parent_distribution(chunk_factory):
    chunks = [
        chunk_factory(1),
        chunk_factory(2, block_type=ContentBlockType.TABLE),
        chunk_factory(3, parent_kind=ParentKind.DOCUMENT),
    ]
    assert export.index_distribution(chunks) == {"table": 1, "text": 2}
    assert export.parent_distribution(chunks) == {"document": 1, "section": 2}
    summary = export.token_summary(chunks)
    assert summary["total"] == 21
    assert summary["min"] == 7
    assert summary["max"] == 7
