"""Тесты извлечения корпуса (REQ-2, REQ-16, B-E6, B-E7).

Быстрые unit-тесты подменяют парсер детерминированной функцией и работают в
``tmp_path``: ни dedoc, ни PDF-воркер не запускаются. Один интеграционный
тест парсит реальный ``input/gost_report.md`` штатным dedoc офлайн и
проверяет, что ``rag_parser/output/`` не изменился (снимок до/после).
"""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from pathlib import Path

import pytest

from eval.cli import main as cli_main
from eval.datasets.extract import (
    EXTRACT_SCHEMA_VERSION,
    DocumentExtractionError,
    ExtractedDocument,
    extract_corpus,
)
from eval.datasets.manifest import DOCUMENT_NAMESPACE, build_manifest
from eval.io.jsonl import read_json, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_CORPUS = REPO_ROOT / "input"
PARSER_OUTPUT = REPO_ROOT / "rag_parser" / "output"
PARSER_TEMP = REPO_ROOT / "rag_parser" / "temp"


def _write(root: Path, relative: str, payload: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _manifest(root: Path, entries: list[tuple[str, str, bytes]]) -> dict:
    """Манифест ``{path, format, sha256, document_id, parser_route}`` для tmp-корпуса.

    ``corpus_root`` — абсолютный путь tmp-каталога: тест не зависит от CWD.
    """
    documents = []
    for relative, format_name, payload in entries:
        _write(root, relative, payload)
        sha256 = hashlib.sha256(payload).hexdigest()
        documents.append(
            {
                "path": relative,
                "format": format_name,
                "sha256": sha256,
                "size_bytes": len(payload),
                "document_id": str(uuid.uuid5(DOCUMENT_NAMESPACE, sha256)),
                "parser_route": (
                    "docling_subprocess" if format_name == "pdf" else "dedoc"
                ),
            }
        )
    return {
        "schema_version": 1,
        "corpus_root": str(root),
        "documents": documents,
    }


def _fake_parser(source: Path, cache: Path) -> ExtractedDocument:
    """Детерминированный парсер: Markdown и дерево зависят только от имени."""
    del cache
    return ExtractedDocument(
        markdown=f"# {source.name}\n\nтекст документа {source.name}\n",
        tree={
            "type": "document",
            "level": 0,
            "text": source.name,
            "children": [],
            "metadata": {},
        },
        versions={"dedoc": "test", "docling": None, "python": "3.12"},
    )


def _meta(out: Path, document_id: str) -> dict:
    return read_json(out / "extracted" / f"{document_id}.meta.json")


def test_warm_skip_by_sha256_does_not_reparse(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("a.txt", "txt", b"alpha")])
    out = tmp_path / "local"
    calls: list[str] = []

    def parser(source: Path, cache: Path) -> ExtractedDocument:
        calls.append(source.name)
        return _fake_parser(source, cache)

    first = extract_corpus(manifest, out, dedoc_parser=parser)
    second = extract_corpus(manifest, out, dedoc_parser=parser)

    assert first["ok"] == 1
    assert second["ok"] == 0
    assert second["warm_skipped"] == 1
    assert calls == ["a.txt"]
    assert second["failures"] == []
    assert read_jsonl(out / "failures.jsonl") == ()
    meta = _meta(out, manifest["documents"][0]["document_id"])
    assert meta["status"] == "ok"
    assert meta["source_sha256"] == manifest["documents"][0]["sha256"]


def test_force_reparses_and_hashes_are_deterministic(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("doc.txt", "txt", b"stable payload")])
    document_id = manifest["documents"][0]["document_id"]
    out = tmp_path / "local"
    calls: list[str] = []

    def parser(source: Path, cache: Path) -> ExtractedDocument:
        calls.append(source.name)
        return _fake_parser(source, cache)

    first = extract_corpus(manifest, out, dedoc_parser=parser)
    first_meta = _meta(out, document_id)
    second = extract_corpus(manifest, out, force=True, dedoc_parser=parser)
    second_meta = _meta(out, document_id)

    assert first["ok"] == second["ok"] == 1
    assert second["warm_skipped"] == 0
    assert calls == ["doc.txt", "doc.txt"]
    assert first_meta["document_id"] == second_meta["document_id"] == document_id
    assert first_meta["markdown_sha256"] == second_meta["markdown_sha256"]
    assert first_meta["tree_sha256"] == second_meta["tree_sha256"]
    assert first_meta["content_group"] == first_meta["markdown_sha256"]


def test_parser_error_is_recorded_and_run_continues(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(
        corpus,
        [("good.txt", "txt", b"good"), ("bad.txt", "txt", b"bad")],
    )
    out = tmp_path / "local"
    bad_suffix = "bad.txt"

    def parser(source: Path, cache: Path) -> ExtractedDocument:
        if source.name == bad_suffix:
            raise RuntimeError(f"boom at {tmp_path}/secret/internal.txt")
        return _fake_parser(source, cache)

    summary = extract_corpus(manifest, out, dedoc_parser=parser)

    assert summary["ok"] == 1
    assert summary["failed"] == 1
    assert summary["skipped"] == 0
    failures = read_jsonl(out / "failures.jsonl")
    assert len(failures) == 1
    failure = failures[0]
    assert failure["error_type"] == "extract_error"
    assert failure["status"] == "failed"
    assert failure["format"] == "txt"
    # Security NFR: ни абсолютных путей, ни трейсбеков в артефакте.
    assert str(tmp_path) not in failure["message"]
    assert "Traceback" not in failure["message"]
    assert "bad.txt" in failure["path"]

    failed_id = manifest["documents"][1]["document_id"]
    failed_meta = _meta(out, failed_id)
    assert failed_meta["status"] == "failed"
    assert failed_meta["error_type"] == "extract_error"
    assert failed_meta["markdown_sha256"] is None
    assert failed_meta["tree_sha256"] is None
    assert failed_meta["content_group"] is None
    assert failed_meta["schema_version"] == EXTRACT_SCHEMA_VERSION

    assert summary["by_format"]["txt"] == {
        "ok": 1,
        "failed": 1,
        "skipped": 0,
        "warm_skipped": 0,
    }


def test_cli_returns_zero_when_document_fails(tmp_path: Path) -> None:
    """REQ-16: битый документ → failures.jsonl, код процесса 0."""
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("empty.txt", "txt", b"")])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "local"

    assert (
        cli_main(
            [
                "extract",
                "--manifest",
                str(manifest_path),
                "--out",
                str(out),
            ]
        )
        == 0
    )

    failures = read_jsonl(out / "failures.jsonl")
    assert len(failures) == 1
    assert failures[0]["error_type"] == "empty_file"
    meta = _meta(out, manifest["documents"][0]["document_id"])
    assert meta["status"] == "failed"


def test_cli_extract_requires_manifest_and_returns_zero_on_success(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("a.txt", "txt", b"alpha")])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "local"

    assert (
        cli_main(
            [
                "extract",
                "--manifest",
                str(manifest_path),
                "--out",
                str(out),
                "--only",
                manifest["documents"][0]["document_id"],
            ]
        )
        == 0
    )

    meta = _meta(out, manifest["documents"][0]["document_id"])
    assert meta["status"] == "ok"
    assert (out / "extracted" / f"{meta['document_id']}.md").is_file()

    assert (
        cli_main(
            [
                "extract",
                "--manifest",
                str(tmp_path / "absent.json"),
                "--out",
                str(out),
            ]
        )
        == 2
    )


def test_only_filters_documents(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(
        corpus,
        [("a.txt", "txt", b"alpha"), ("b.txt", "txt", b"beta")],
    )
    out = tmp_path / "local"
    chosen = manifest["documents"][1]["document_id"]

    summary = extract_corpus(
        manifest, out, only={chosen}, dedoc_parser=_fake_parser
    )

    assert summary["documents"] == 1
    assert summary["ok"] == 1
    assert (out / "extracted" / f"{chosen}.md").is_file()
    skipped_id = manifest["documents"][0]["document_id"]
    assert not (out / "extracted" / f"{skipped_id}.md").exists()


def test_pdf_without_interpreter_is_skipped_not_failed(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("scan.pdf", "pdf", b"%PDF-1.4 fake")])
    out = tmp_path / "local"
    document_id = manifest["documents"][0]["document_id"]

    summary = extract_corpus(
        manifest,
        out,
        pdf_python=tmp_path / "absent" / "python",
    )

    assert summary["skipped"] == 1
    assert summary["failed"] == 0
    assert summary["ok"] == 0
    meta = _meta(out, document_id)
    assert meta["status"] == "skipped"
    assert meta["error_type"] == "docling_not_installed"
    assert meta["markdown_sha256"] is None
    assert meta["tree_sha256"] is None
    assert meta["parser_versions"]["python_pdf"] is None
    failures = read_jsonl(out / "failures.jsonl")
    assert len(failures) == 1
    assert failures[0]["error_type"] == "docling_not_installed"
    assert failures[0]["status"] == "skipped"


def test_parser_dependency_error_marks_skipped(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("doc.pdf", "pdf", b"%PDF-1.4 fake")])
    out = tmp_path / "local"

    def parser(source: Path, cache: Path) -> ExtractedDocument:
        del source, cache
        raise DocumentExtractionError(
            "docling_not_installed", "Docling is not installed", skipped=True
        )

    summary = extract_corpus(manifest, out, pdf_parser=parser)

    assert summary["skipped"] == 1
    assert summary["failed"] == 0


def _stub_interpreter(tmp_path: Path, body: str) -> Path:
    """Исполняемый «интерпретатор»-заглушка для контракта PDF-воркера.

    На ``-c`` (проверка версии) печатает ``3.99.0``, иначе выполняет
    ``body`` (уже после ``src, result = args``).
    """
    stub = tmp_path / "stub_pdf_python.py"
    stub.write_text(
        f"""#!{sys.executable}
import json
import sys
import time

args = sys.argv[1:]
if args[:1] == ["-c"]:
    print("3.99.0")
    raise SystemExit(0)
worker, src, result = args
{body}
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


def test_pdf_subprocess_success_contract(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("doc.pdf", "pdf", b"%PDF-1.4 fake")])
    document_id = manifest["documents"][0]["document_id"]
    out = tmp_path / "local"
    stub = _stub_interpreter(
        tmp_path,
        """
with open(result, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "markdown": "# pdf " + src,
            "tree": {"type": "document", "children": []},
            "metadata": {},
            "versions": {"dedoc": "stub", "docling": "stub", "python": "3.99.0"},
        },
        handle,
    )
""",
    )

    summary = extract_corpus(manifest, out, pdf_python=stub, cache_dir=tmp_path / "c")

    assert summary["ok"] == 1
    meta = _meta(out, document_id)
    assert meta["status"] == "ok"
    assert meta["parser_versions"]["docling"] == "stub"
    assert meta["parser_versions"]["python_pdf"] == "3.99.0"
    assert (out / "extracted" / f"{document_id}.tree.json").is_file()


def test_pdf_subprocess_failure_is_sanitized(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("doc.pdf", "pdf", b"%PDF-1.4 fake")])
    out = tmp_path / "local"
    stub = _stub_interpreter(
        tmp_path,
        """
sys.stderr.write("boom at /secret/absolute/path/file.py\\n")
raise SystemExit(1)
""",
    )

    summary = extract_corpus(manifest, out, pdf_python=stub, cache_dir=tmp_path / "c")

    assert summary["failed"] == 1
    failure = read_jsonl(out / "failures.jsonl")[0]
    assert failure["error_type"] == "pdf_subprocess_failed"
    assert "/secret" not in failure["message"]
    assert "Traceback" not in failure["message"]
    assert len(failure["message"]) <= 2048


def test_pdf_subprocess_docling_missing_exit_code(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("doc.pdf", "pdf", b"%PDF-1.4 fake")])
    document_id = manifest["documents"][0]["document_id"]
    out = tmp_path / "local"
    stub = _stub_interpreter(
        tmp_path,
        """
sys.stderr.write("Docling is not installed in the pdf interpreter\\n")
raise SystemExit(3)
""",
    )

    summary = extract_corpus(manifest, out, pdf_python=stub, cache_dir=tmp_path / "c")

    assert summary["skipped"] == 1
    assert summary["failed"] == 0
    meta = _meta(out, document_id)
    assert meta["status"] == "skipped"
    assert meta["error_type"] == "docling_not_installed"
    # Версия интерпретатора известна: документ не маскируется нулями.
    assert meta["parser_versions"]["python_pdf"] == "3.99.0"


def test_pdf_subprocess_timeout(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    manifest = _manifest(corpus, [("doc.pdf", "pdf", b"%PDF-1.4 fake")])
    out = tmp_path / "local"
    stub = _stub_interpreter(tmp_path, "time.sleep(5)\n")

    summary = extract_corpus(
        manifest,
        out,
        pdf_python=stub,
        cache_dir=tmp_path / "c",
        pdf_timeout_s=0.2,
    )

    assert summary["failed"] == 1
    failure = read_jsonl(out / "failures.jsonl")[0]
    assert failure["error_type"] == "pdf_subprocess_failed"
    assert "timed out" in failure["message"]


def _snapshot(*roots: Path) -> tuple[tuple[str, int], ...]:
    """Слепок файлов каталогов: относительный путь + размер."""
    entries: list[tuple[str, int]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                entries.append((path.relative_to(root).as_posix(), path.stat().st_size))
    return tuple(entries)


@pytest.mark.skipif(not (REAL_CORPUS / "gost_report.md").is_file(), reason="нет input/")
def test_real_gost_report_md_is_extracted_without_output_side_effects(
    tmp_path: Path,
) -> None:
    """Один реальный dedoc-документ офлайн + неизменность ``rag_parser/output/``."""
    full_manifest = build_manifest(REAL_CORPUS)
    record = next(
        document
        for document in full_manifest["documents"]
        if document["path"] == "gost_report.md"
    )
    manifest = {
        "schema_version": 1,
        "corpus_root": str(REAL_CORPUS),
        "documents": [record],
    }
    out = tmp_path / "local"
    before = _snapshot(PARSER_OUTPUT, PARSER_TEMP)

    summary = extract_corpus(manifest, out, cache_dir=tmp_path / "cache")

    after = _snapshot(PARSER_OUTPUT, PARSER_TEMP)
    assert summary["ok"] == 1
    assert summary["failed"] == 0
    assert before == after, "rag_parser/output или rag_parser/temp изменились"

    document_id = record["document_id"]
    markdown = (out / "extracted" / f"{document_id}.md").read_text(encoding="utf-8")
    tree = read_json(out / "extracted" / f"{document_id}.tree.json")
    meta = _meta(out, document_id)

    assert markdown.strip()
    assert tree["type"] == "document"
    assert tree["children"]
    assert meta["status"] == "ok"
    assert meta["document_id"] == document_id
    assert meta["markdown_sha256"] == hashlib.sha256(
        markdown.encode("utf-8")
    ).hexdigest()
    assert meta["tree_sha256"]
    assert meta["content_group"] == meta["markdown_sha256"]
    assert meta["parser_versions"]["dedoc"]
    assert meta["parser_versions"]["python_eval"]
    assert meta["error_type"] is None
