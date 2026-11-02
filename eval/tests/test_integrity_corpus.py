"""Отчёт целостности корпуса: ``integrity.csv`` и ``integrity_summary.json``.

Проверяется контракт E2-T3: ровно ``2 × ok_documents`` строк, значения долей
в ``[0, 1]``, failed-документ отсутствует в чанках/метриках и присутствует в
``failures.jsonl``, агрегаты по чанкеру и (чанкер, формат) согласованы со
сводкой чанкинга. Текст документов в CSV не попадает.
"""

from __future__ import annotations

import csv
import hashlib
import json
import uuid
from pathlib import Path

import pytest

from eval.datasets.chunk import chunk_corpus
from eval.datasets.integrity import (
    INTEGRITY_CSV_FIELDS,
    INTEGRITY_CSV_FILE,
    INTEGRITY_SUMMARY_FILE,
    UNIT_INTERVAL_FIELDS,
    build_integrity_report,
)
from eval.io.jsonl import read_json, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_EXTRACTED = REPO_ROOT / "eval" / "datasets" / "local" / "extracted"

_SECRET_WORD = "уникальноесловодокумента"
_MARKDOWN = f"""# Регламент {_SECRET_WORD}

Абзац с общими положениями и описанием {_SECRET_WORD}.

## Порядок

Второй абзац уточняет порядок действий.

| Показатель | Значение |
|---|---|
| Альфа | 10 |
| Бета | 20 |
"""

_MARKDOWN_2 = """# Второй документ

Короткий текст второго документа для проверки агрегатов.
"""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _entry(document_id: str, *, path: str, format_name: str, markdown: str) -> dict:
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


def _corpus(tmp_path: Path) -> tuple[dict, Path, list[str], str]:
    """2 ok-документа + 1 failed; возвращает manifest/out/ok_ids/failed_id."""
    out = tmp_path / "local"
    md_id = str(uuid.uuid4())
    txt_id = str(uuid.uuid4())
    failed_id = str(uuid.uuid4())
    _write_extracted(out, document_id=md_id, markdown=_MARKDOWN)
    _write_extracted(
        out,
        document_id=txt_id,
        markdown=_MARKDOWN_2,
        path="second.txt",
        format_name="txt",
    )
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
    manifest = {
        "schema_version": 1,
        "documents": [
            _entry(md_id, path="doc.md", format_name="md", markdown=_MARKDOWN),
            _entry(
                txt_id,
                path="second.txt",
                format_name="txt",
                markdown=_MARKDOWN_2,
            ),
            _entry(
                failed_id,
                path="ресурс бфо.docx",
                format_name="docx",
                markdown="",
            ),
        ],
    }
    return manifest, out, [md_id, txt_id], failed_id


def _read_csv(out: Path) -> tuple[list[str], list[dict[str, str]]]:
    with (out / INTEGRITY_CSV_FILE).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    return header, rows


def test_csv_header_and_row_count(tmp_path: Path) -> None:
    manifest, out, ok_ids, failed_id = _corpus(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    build_integrity_report(out / "extracted", out, manifest)

    header, rows = _read_csv(out)

    assert header == list(INTEGRITY_CSV_FIELDS)
    assert len(rows) == 2 * len(ok_ids)
    assert {row["document_id"] for row in rows} == set(ok_ids)
    assert failed_id not in {row["document_id"] for row in rows}
    assert {row["chunker"] for row in rows} == {"recursive", "token"}
    assert {row["format"] for row in rows} == {"md", "txt"}


def test_share_metrics_are_in_unit_interval(tmp_path: Path) -> None:
    manifest, out, _, _ = _corpus(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    build_integrity_report(out / "extracted", out, manifest)
    _, rows = _read_csv(out)

    for row in rows:
        for name in UNIT_INTERVAL_FIELDS:
            value = float(row[name])
            assert 0.0 <= value <= 1.0, (name, value)
        assert float(row["table_ratio"]) >= 0.0
        assert int(row["chunks_total"]) > 0
        assert int(row["chunks_total"]) == len(
            read_json(
                out
                / "chunks"
                / f"{row['document_id']}.{row['chunker']}.json"
            )["chunks"]
        )


def test_csv_does_not_contain_document_text(tmp_path: Path) -> None:
    manifest, out, _, _ = _corpus(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    build_integrity_report(out / "extracted", out, manifest)

    content = (out / INTEGRITY_CSV_FILE).read_text(encoding="utf-8")

    assert _SECRET_WORD not in content


def test_summary_aggregates_by_chunker_and_format(tmp_path: Path) -> None:
    manifest, out, _, failed_id = _corpus(tmp_path)
    chunk_summary = chunk_corpus(out / "extracted", manifest, out)
    summary = build_integrity_report(out / "extracted", out, manifest)

    assert summary["failed_documents"] == 1
    assert summary["failed_document_ids"] == [failed_id]
    assert summary["failed_by_format"] == {"docx": 1}
    assert summary["rows_total"] == 4
    assert summary["documents"] == 2
    assert summary["missing_artifacts"] == []
    assert set(summary["by_chunker"]) == {"recursive", "token"}
    for chunker in ("recursive", "token"):
        aggregate = summary["by_chunker"][chunker]
        assert aggregate["documents"] == 2
        assert aggregate["failed_documents"] == 1
        assert aggregate["chunks_total"] == chunk_summary["chunks_total"][chunker]
        assert set(summary["by_chunker_format"][chunker]) == {"md", "txt"}
        assert (
            summary["by_chunker_format"][chunker]["md"]["failed_documents"]
            == 0
        )

    assert read_json(out / INTEGRITY_SUMMARY_FILE) == summary


def test_missing_artifact_is_reported_not_invented(tmp_path: Path) -> None:
    manifest, out, ok_ids, _ = _corpus(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    (out / "chunks" / f"{ok_ids[0]}.token.json").unlink()

    summary = build_integrity_report(out / "extracted", out, manifest)

    assert summary["rows_total"] == 3
    assert len(summary["missing_artifacts"]) == 1
    missing = summary["missing_artifacts"][0]
    assert missing["document_id"] == ok_ids[0]
    assert missing["chunker"] == "token"


def test_failed_document_is_in_failures_and_not_in_chunks(tmp_path: Path) -> None:
    manifest, out, _, failed_id = _corpus(tmp_path)
    chunk_corpus(out / "extracted", manifest, out)
    build_integrity_report(out / "extracted", out, manifest)

    failures = read_jsonl(out / "failures.jsonl")

    assert [row["document_id"] for row in failures] == [failed_id]
    assert failures[0]["path"] == "ресурс бфо.docx"
    assert not list((out / "chunks").glob(f"{failed_id}.*.json"))


def _real_smallest_document() -> tuple[str, str, str]:
    """Наименьший реальный ok-документ: (id, format, markdown)."""
    if not REAL_EXTRACTED.is_dir():
        pytest.skip("real extracted corpus is not available")
    candidates = []
    for meta_path in REAL_EXTRACTED.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("status") != "ok":
            continue
        markdown_path = REAL_EXTRACTED / f"{meta['document_id']}.md"
        if markdown_path.is_file():
            candidates.append((markdown_path.stat().st_size, meta, markdown_path))
    if not candidates:
        pytest.skip("no ok-documents in extracted corpus")
    _, meta, markdown_path = min(candidates, key=lambda item: item[0])
    return (
        str(meta["document_id"]),
        str(meta.get("format") or ""),
        markdown_path.read_text(encoding="utf-8"),
    )


def test_integrity_on_real_document_is_bounded(tmp_path: Path) -> None:
    document_id, format_name, markdown = _real_smallest_document()
    out = tmp_path / "local"
    _write_extracted(
        out,
        document_id=document_id,
        markdown=markdown,
        path="real",
        format_name=format_name,
    )
    manifest = {
        "schema_version": 1,
        "documents": [
            _entry(
                document_id,
                path="real",
                format_name=format_name,
                markdown=markdown,
            )
        ],
    }

    chunk_corpus(out / "extracted", manifest, out)
    summary = build_integrity_report(out / "extracted", out, manifest)
    _, rows = _read_csv(out)

    assert summary["rows_total"] == 2
    assert len(rows) == 2
    for row in rows:
        for name in UNIT_INTERVAL_FIELDS:
            assert 0.0 <= float(row[name]) <= 1.0
        assert int(row["chunks_total"]) > 0
