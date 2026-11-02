"""Тесты чанкинга корпуса и артефактов (REQ-2, B-E7, TECH-6).

Unit-тесты работают в ``tmp_path`` на синтетическом Markdown: ни парсеров, ни
сети. Проверяются детерминизм ``chunk_id``, контракт ``chunks.json``,
``token_count = BPE(text)``, warm-skip/``--force``, изоляция failed-документа
и CLI-команда ``chunk``.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import pytest

from eval.cli import main as cli_main
from eval.datasets.chunk import (
    CHUNK_NAMESPACE,
    CHUNK_RECORD_KEYS,
    CHUNK_SCHEMA_VERSION,
    CHUNK_SIZE,
    CHUNKER_VERSION,
    OVERLAP,
    artifact_from_chunks,
    canonical_chunk_id,
    canonicalize_chunks,
    chunk_corpus,
)
from eval.errors import EvalConfigError, EvalDataError
from eval.io.jsonl import read_json, read_jsonl
from rag_parser.chunkers.base import count_tokens

_MARKDOWN = """# Регламент

Первый абзац документа описывает общий порядок работы подразделения.

## Раздел первый

Второй абзац содержит уточнения и ссылки на приложения.

| Показатель | Значение |
|---|---|
| Альфа | 10 |
| Бета | 20 |

## Раздел второй

Третий абзац завершает документ и фиксирует ответственность.
"""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _manifest_entry(
    document_id: str, *, path: str, format_name: str, markdown: str
) -> dict:
    return {
        "document_id": document_id,
        "path": path,
        "format": format_name,
        "sha256": _sha256(markdown),
        "size_bytes": len(markdown.encode("utf-8")),
        "parser_route": "dedoc",
    }


def _write_extracted(
    out: Path,
    *,
    document_id: str,
    markdown: str | None,
    status: str = "ok",
    path: str = "doc.md",
    format_name: str = "md",
    error_type: str | None = None,
    error_message: str | None = None,
) -> None:
    """Пишет ``extracted/<id>.md`` и ``meta.json`` как E2-T2."""
    extracted = out / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    if status == "ok" and markdown is not None:
        (extracted / f"{document_id}.md").write_text(markdown, encoding="utf-8")
        markdown_sha256 = _sha256(markdown)
    else:
        markdown_sha256 = None
    meta = {
        "schema_version": 1,
        "document_id": document_id,
        "path": path,
        "format": format_name,
        "source_sha256": _sha256(markdown or document_id),
        "markdown_sha256": markdown_sha256,
        "tree_sha256": None,
        "content_group": markdown_sha256,
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
    }
    (extracted / f"{document_id}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )


def _single_document(tmp_path: Path) -> tuple[dict, Path, str, str]:
    """Корпус из одного ok-документа; возвращает manifest/out/id/markdown."""
    document_id = str(uuid.uuid4())
    out = tmp_path / "local"
    _write_extracted(out, document_id=document_id, markdown=_MARKDOWN)
    manifest = {
        "schema_version": 1,
        "documents": [
            _manifest_entry(
                document_id, path="doc.md", format_name="md", markdown=_MARKDOWN
            )
        ],
    }
    return manifest, out, document_id, _MARKDOWN


def _artifact_path(out: Path, document_id: str, chunker: str) -> Path:
    return out / "chunks" / f"{document_id}.{chunker}.json"


def test_chunk_id_is_deterministic_and_input_dependent() -> None:
    document_id = str(uuid.uuid4())
    other_document = str(uuid.uuid4())

    first = canonical_chunk_id(document_id, "recursive", 0)
    second = canonical_chunk_id(document_id, "recursive", 0)

    assert first == second
    assert first == uuid.uuid5(
        CHUNK_NAMESPACE, f"{document_id}:recursive:0"
    )
    assert canonical_chunk_id(document_id, "token", 0) != first
    assert canonical_chunk_id(document_id, "recursive", 1) != first
    assert canonical_chunk_id(other_document, "recursive", 0) != first


def test_two_runs_produce_identical_artifacts(tmp_path: Path) -> None:
    """Детерминизм: повторный ``--force`` даёт байт-в-байт те же файлы."""
    manifest, out, document_id, _ = _single_document(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    first = {
        chunker: _artifact_path(out, document_id, chunker).read_bytes()
        for chunker in ("recursive", "token")
    }

    chunk_corpus(out / "extracted", manifest, out, force=True)
    second = {
        chunker: _artifact_path(out, document_id, chunker).read_bytes()
        for chunker in ("recursive", "token")
    }

    assert first == second


def test_artifact_contract_and_canonical_fields(tmp_path: Path) -> None:
    manifest, out, document_id, markdown = _single_document(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)

    artifact = read_json(_artifact_path(out, document_id, "recursive"))

    assert artifact["document_id"] == document_id
    assert artifact["document_sha256"] == _sha256(markdown)
    assert artifact["chunker"] == "recursive"
    assert artifact["chunk_size"] == CHUNK_SIZE
    assert artifact["overlap"] == OVERLAP
    assert artifact["chunker_version"] == CHUNKER_VERSION
    assert artifact["chunks_total"] == len(artifact["chunks"])
    assert artifact["chunks_total"] > 0
    for index, chunk in enumerate(artifact["chunks"]):
        assert set(chunk) == set(CHUNK_RECORD_KEYS)
        assert len(chunk) == len(CHUNK_RECORD_KEYS)
        assert chunk["chunk_id"] == str(
            canonical_chunk_id(document_id, "recursive", index)
        )
        assert chunk["sequence"] == index
        assert chunk["token_count"] == count_tokens(chunk["text"])
        assert chunk["parent_id"] is not None
        assert isinstance(chunk["chunk_order"], int)
        assert chunk["block_type"] in {"text", "table"}


def test_canonicalize_does_not_mutate_input_chunks(tmp_path: Path) -> None:
    manifest, out, document_id, _ = _single_document(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    artifact = read_json(_artifact_path(out, document_id, "recursive"))
    from eval.datasets.integrity import chunk_from_record

    records = tuple(
        chunk_from_record(item, document_id=document_id)
        for item in artifact["chunks"]
    )
    original_ids = tuple(chunk.id for chunk in records)
    canonical = canonicalize_chunks(
        records, document_id=document_id, chunker="recursive"
    )

    assert tuple(chunk.id for chunk in records) == original_ids
    assert all(
        chunk.id != original and chunk.text == original.text
        for chunk, original in zip(canonical, records)
    )


def test_warm_skip_then_force_rewrites(tmp_path: Path) -> None:
    manifest, out, document_id, _ = _single_document(tmp_path)
    first = chunk_corpus(out / "extracted", manifest, out)
    assert first["warm_skipped"] == 0
    assert first["by_chunker"]["recursive"]["written"] == 1

    before = {
        chunker: _artifact_path(out, document_id, chunker).read_bytes()
        for chunker in ("recursive", "token")
    }
    second = chunk_corpus(out / "extracted", manifest, out)
    after = {
        chunker: _artifact_path(out, document_id, chunker).read_bytes()
        for chunker in ("recursive", "token")
    }

    assert second["warm_skipped"] == 2
    assert second["by_chunker"]["recursive"]["written"] == 0
    assert second["chunks_total"] == first["chunks_total"]
    assert before == after

    forced = chunk_corpus(out / "extracted", manifest, out, force=True)
    assert forced["warm_skipped"] == 0
    assert forced["by_chunker"]["token"]["written"] == 1


def test_failed_document_is_skipped_and_reported(tmp_path: Path) -> None:
    out = tmp_path / "local"
    ok_id = str(uuid.uuid4())
    failed_id = str(uuid.uuid4())
    _write_extracted(out, document_id=ok_id, markdown=_MARKDOWN)
    _write_extracted(
        out,
        document_id=failed_id,
        markdown=None,
        status="failed",
        path="ресурс бфо.docx",
        format_name="docx",
        error_type="document_parse_error",
        error_message="boom",
    )
    # Запись E2-T2 уже лежит в failures.jsonl — чанкинг не должен её дублировать.
    (out / "failures.jsonl").write_text(
        json.dumps(
            {
                "document_id": failed_id,
                "path": "ресурс бфо.docx",
                "format": "docx",
                "status": "failed",
                "error_type": "document_parse_error",
                "message": "boom",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "documents": [
            _manifest_entry(ok_id, path="doc.md", format_name="md", markdown=_MARKDOWN),
            _manifest_entry(
                failed_id,
                path="ресурс бфо.docx",
                format_name="docx",
                markdown="",
            ),
        ],
    }

    summary = chunk_corpus(out / "extracted", manifest, out)

    assert summary["ok"] == 1
    assert summary["failed"] == 1
    assert not list((out / "chunks").glob(f"{failed_id}.*.json"))
    assert len(list((out / "chunks").glob(f"{ok_id}.*.json"))) == 2
    failures = read_jsonl(out / "failures.jsonl")
    assert len(failures) == 1
    assert failures[0]["document_id"] == failed_id
    assert failures[0]["path"] == "ресурс бфо.docx"


def test_missing_meta_is_reported_without_abort(tmp_path: Path) -> None:
    out = tmp_path / "local"
    out.mkdir()
    document_id = str(uuid.uuid4())
    manifest = {
        "documents": [
            _manifest_entry(
                document_id, path="ghost.md", format_name="md", markdown=_MARKDOWN
            )
        ]
    }

    summary = chunk_corpus(out / "extracted", manifest, out)

    assert summary["failed"] == 1
    failures = read_jsonl(out / "failures.jsonl")
    assert failures[0]["error_type"] == "extract_missing"
    assert failures[0]["stage"] == "chunk"


def test_unsupported_chunker_is_rejected(tmp_path: Path) -> None:
    manifest, out, _, _ = _single_document(tmp_path)
    with pytest.raises(EvalConfigError):
        chunk_corpus(
            out / "extracted", manifest, out, chunkers=("semantic",)
        )


def test_summary_by_format_and_chunkers(tmp_path: Path) -> None:
    manifest, out, _, _ = _single_document(tmp_path)
    summary = chunk_corpus(out / "extracted", manifest, out)

    assert summary["schema_version"] == CHUNK_SCHEMA_VERSION
    assert summary["chunk_size"] == CHUNK_SIZE
    assert summary["overlap"] == OVERLAP
    assert summary["by_format"]["md"]["documents"] == 1
    for chunker in ("recursive", "token"):
        assert summary["by_format"]["md"]["chunks"][chunker] > 0
        assert summary["chunks_total"][chunker] > 0


def test_artifact_from_chunks_rejects_token_mismatch() -> None:
    from eval.datasets.integrity import chunk_from_record

    document_id = str(uuid.uuid4())
    record = {
        "chunk_id": str(uuid.uuid4()),
        "sequence": 0,
        "text": "слово слово",
        "text_for_embedding": None,
        "token_count": 999,
        "parent_id": "h_1",
        "chunk_order": 0,
        "block_type": "text",
        "breadcrumb": None,
    }
    chunk = chunk_from_record(record, document_id=document_id)
    with pytest.raises(EvalDataError):
        artifact_from_chunks(
            (chunk,),
            document_id=document_id,
            document_sha256="x",
            chunker="recursive",
        )


def test_cli_chunk_writes_artifacts_and_returns_zero(tmp_path: Path) -> None:
    manifest, out, document_id, _ = _single_document(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert (
        cli_main(
            ["chunk", "--manifest", str(manifest_path), "--out", str(out)]
        )
        == 0
    )
    assert _artifact_path(out, document_id, "recursive").is_file()
    assert _artifact_path(out, document_id, "token").is_file()
    assert (out / "integrity.csv").is_file()
    assert (out / "integrity_summary.json").is_file()

    assert (
        cli_main(
            [
                "chunk",
                "--manifest",
                str(manifest_path),
                "--out",
                str(out),
                "--chunkers",
                "semantic",
            ]
        )
        == 2
    )
