"""Тесты манифеста корпуса (REQ-1, RISK-7, RISK-13, B-E7).

Все тесты, кроме проверки реального ``input/``, работают на ``tmp_path``:
сеть, веса и Qdrant не нужны, ``rag_parser`` импортируется только ради
списка расширений. Реальный корпус читается, но не изменяется.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import pytest

from eval.cli import main as cli_main
from eval.config import canonical_json
from eval.datasets.manifest import (
    DOCUMENT_NAMESPACE,
    TARGET_FORMATS,
    build_manifest,
)
from eval.errors import EvalDataError

REAL_CORPUS = Path(__file__).resolve().parents[2] / "input"

ALL_FORMATS = set(TARGET_FORMATS)


def _write(root: Path, relative: str, payload: bytes) -> Path:
    """Создаёт файл внутри ``root`` (родительские каталоги — по необходимости)."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _make_full_corpus(root: Path) -> None:
    """14 целевых форматов × 2 уникальных файла = полное покрытие."""
    for format_name in TARGET_FORMATS:
        for index in range(2):
            _write(
                root,
                f"docs/{format_name}-{index}.{format_name}",
                f"{format_name}:{index}".encode(),
            )


def test_full_coverage_requires_fourteen_formats_and_two_files(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _make_full_corpus(root)

    manifest = build_manifest(root)

    assert manifest["files_total"] == 28
    assert manifest["formats_covered"] == 14
    assert manifest["coverage"] == "full"
    assert manifest["missing_formats"] == []
    assert manifest["degraded_reasons"] == []
    assert manifest["docs_per_format"] == {name: 2 for name in TARGET_FORMATS}


def test_degraded_coverage_lists_missing_and_thin_formats(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _write(root, "a.txt", b"one")
    _write(root, "b.md", b"two")

    manifest = build_manifest(root)

    assert manifest["files_total"] == 2
    assert manifest["formats_covered"] == 2
    assert manifest["coverage"] == "degraded"
    assert manifest["docs_per_format"] == {"md": 1, "txt": 1}
    assert manifest["missing_formats"] == sorted(ALL_FORMATS - {"md", "txt"})
    assert "missing_formats: " in manifest["degraded_reasons"][0]
    assert manifest["degraded_reasons"][1] == "docs_per_format_lt_2: md, txt"


def test_duplicate_sha256_is_kept_and_marked(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _write(root, "a/first.txt", b"same bytes")
    _write(root, "b/second.txt", b"same bytes")
    _write(root, "c/unique.md", b"other bytes")

    manifest = build_manifest(root)
    documents = {document["path"]: document for document in manifest["documents"]}

    assert manifest["files_total"] == 3
    assert set(documents) == {"a/first.txt", "b/second.txt", "c/unique.md"}
    assert documents["a/first.txt"]["sha256"] == documents["b/second.txt"]["sha256"]
    assert "duplicate_of" not in documents["a/first.txt"]
    assert documents["b/second.txt"]["duplicate_of"] == "a/first.txt"
    assert "duplicate_of" not in documents["c/unique.md"]


def test_directories_images_and_hidden_files_are_ignored(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _write(root, "input/keep.txt", b"keep")
    _write(root, "input/nested/deeper.md", b"deeper")
    _write(root, "input/etalon/etalon.md", b"reference artifacts")
    _write(root, "input/picture.png", b"png")
    _write(root, "input/photo.JPG", b"jpg")
    _write(root, "input/.~lock.keep.txt#", b"libreoffice lock")
    _write(root, "input/.hidden/secret.md", b"hidden directory")

    manifest = build_manifest(root)
    paths = [document["path"] for document in manifest["documents"]]

    assert paths == ["input/keep.txt", "input/nested/deeper.md"]
    assert all(not path.startswith("/") for path in paths)
    assert all("etalon" not in path for path in paths)


def test_documents_are_sorted_by_relative_posix_path(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _write(root, "b.txt", b"b")
    _write(root, "a/z.md", b"z")
    _write(root, "a/a.txt", b"a")

    paths = [document["path"] for document in build_manifest(root)["documents"]]

    assert paths == sorted(paths)
    assert paths == ["a/a.txt", "a/z.md", "b.txt"]


def test_parser_route_and_format_are_derived_from_extension(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _write(root, "report.PDF", b"%PDF-1.4 fake")
    _write(root, "notes.TXT", "текст".encode("utf-8"))

    documents = {
        document["format"]: document
        for document in build_manifest(root)["documents"]
    }

    assert documents["pdf"]["format"] == "pdf"
    assert documents["pdf"]["parser_route"] == "docling_subprocess"
    assert documents["txt"]["format"] == "txt"
    assert documents["txt"]["parser_route"] == "dedoc"


def test_sha256_matches_file_bytes(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    payload = b"payload for hashing"
    source = _write(root, "a.txt", payload)

    document = build_manifest(root)["documents"][0]

    assert document["sha256"] == hashlib.sha256(payload).hexdigest()
    assert document["size_bytes"] == source.stat().st_size


def test_document_id_is_deterministic_and_path_independent(tmp_path: Path) -> None:
    payload = b"stable content"
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    _write(root_a, "original.txt", payload)
    renamed = _write(root_b, "renamed.md", payload)
    os.utime(renamed, (1_000_000, 1_000_000))  # mtime не должен влиять

    first = build_manifest(root_a)
    second = build_manifest(root_a)
    other = build_manifest(root_b)

    document_id = first["documents"][0]["document_id"]
    assert document_id == second["documents"][0]["document_id"]
    assert document_id == other["documents"][0]["document_id"]

    expected = uuid.uuid5(DOCUMENT_NAMESPACE, hashlib.sha256(payload).hexdigest())
    assert document_id == str(expected)


def test_input_sha256_is_stable_and_changes_on_byte_swap(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _write(root, "a.txt", b"one")
    _write(root, "b.md", b"two")

    first = build_manifest(root)
    second = build_manifest(root)

    assert first["input_sha256"] == second["input_sha256"]
    body = {key: value for key, value in first.items() if key != "input_sha256"}
    assert hashlib.sha256(canonical_json(body)).hexdigest() == first["input_sha256"]

    _write(root, "b.md", b"twO")
    mutated = build_manifest(root)

    assert mutated["input_sha256"] != first["input_sha256"]


def test_missing_corpus_root_raises_data_error(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError):
        build_manifest(tmp_path / "absent")


def test_cli_manifest_writes_atomic_json_and_returns_two_on_error(
    tmp_path: Path,
) -> None:
    root = tmp_path / "corpus"
    _write(root, "a.txt", b"one")
    target = tmp_path / "out" / "manifest.json"

    assert cli_main(["manifest", "--input", str(root), "--out", str(target)]) == 0

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["files_total"] == 1
    assert data["schema_version"] == 1
    # Временных файлов атомарной записи не осталось.
    assert [path.name for path in target.parent.iterdir()] == ["manifest.json"]

    assert (
        cli_main(
            ["manifest", "--input", str(tmp_path / "absent"), "--out", str(target)]
        )
        == 2
    )
    # Прежний артефакт не повреждён неудачным запуском.
    assert json.loads(target.read_text(encoding="utf-8"))["files_total"] == 1


@pytest.mark.skipif(not REAL_CORPUS.is_dir(), reason="корпус input/ недоступен")
def test_real_corpus_reports_degraded_coverage() -> None:
    """AC-1 (degraded): факты реального ``input/`` на 2026-11-02."""
    manifest = build_manifest(REAL_CORPUS)

    assert manifest["files_total"] == 21
    assert manifest["formats_covered"] == 10
    assert manifest["coverage"] == "degraded"
    assert manifest["missing_formats"] == ["csv", "htm", "tsv", "xls"]
    assert manifest["docs_per_format"]["pdf"] == 9
    assert manifest["docs_per_format"]["docx"] == 4

    paths = [document["path"] for document in manifest["documents"]]
    assert all(not path.startswith("/") for path in paths)
    assert all("etalon" not in path and not path.startswith(".") for path in paths)
    assert all(
        Path(path).suffix.lower() not in {".png", ".jpg", ".jpeg"} for path in paths
    )
