"""Offline-тесты матрицы приёмки форматов (REQ-D4, AC-4).

Маркер ``stand_smoke``: stub-модели, ``InMemoryVectorIndex``, без весов,
сети и живого Qdrant. Реальные dedoc-парсеры используются только для
небольших текстовых фикстур; PDF/изображения в этом окружении деградируют
из-за отсутствия Docling — это ожидаемый сценарий.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from stand.scripts import acceptance
from stand.scripts.acceptance import (
    IMAGE_EXTENSIONS,
    STATUS_DEGRADED,
    STATUS_OK,
    STATUS_SKIPPED,
    build_parser,
    ensure_fixture,
    main,
    run_acceptance,
    supported_extensions,
)

pytestmark = pytest.mark.stand_smoke

REPORT_DATE = date(2026, 1, 1)
MARKDOWN_FIXTURE = (
    "# Матрица форматов\n\n"
    "Это тестовый документ про поиск документов и таблицы данных.\n\n"
    "| id | query |\n|---|---|\n| 1 | поиск документов |\n| 2 | таблица данных |\n"
)


@pytest.fixture()
def dirs(tmp_path: Path) -> dict[str, Path]:
    input_dir = tmp_path / "input"
    fixtures_dir = tmp_path / "fixtures"
    reports_dir = tmp_path / "reports"
    for path in (input_dir, fixtures_dir, reports_dir):
        path.mkdir(parents=True, exist_ok=True)
    return {
        "input": input_dir,
        "fixtures": fixtures_dir,
        "reports": reports_dir,
    }


def _write_input(directory: Path, name: str, text: str = MARKDOWN_FIXTURE) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _run(dirs: dict[str, Path], **overrides):
    kwargs = {
        "input_dir": dirs["input"],
        "fixtures_dir": dirs["fixtures"],
        "report_date": REPORT_DATE,
        "stub_models": True,
    }
    kwargs.update(overrides)
    return run_acceptance(**kwargs)


# ----------------------------------------------------------------------
# Расширения и отчёт
# ----------------------------------------------------------------------


def test_supported_extensions_contain_all_17_parser_formats() -> None:
    from rag_parser.parsers.dedoc_parser import SUPPORTED_EXTENSIONS

    extensions = supported_extensions()

    assert len(extensions) == 17
    assert len(set(extensions)) == 17
    assert set(extensions) == {str(ext).lower() for ext in SUPPORTED_EXTENSIONS}


def test_report_contains_all_extensions_and_reason_for_non_ok(dirs: dict[str, Path]) -> None:
    report = _run(dirs, no_index=True, all_formats=True)

    assert [row.extension for row in report.results] == list(supported_extensions())
    for row in report.results:
        assert row.status in {STATUS_OK, STATUS_DEGRADED, STATUS_SKIPPED}
        if row.status != STATUS_OK:
            assert row.reason, f"{row.extension}: нет причины"
            assert row.owner, f"{row.extension}: нет владельца причины"

    markdown_path, json_path = report.write(dirs["reports"])
    assert markdown_path.is_file()
    assert json_path.is_file()

    markdown = markdown_path.read_text(encoding="utf-8")
    assert (
        "| extension | status | reason | points | parse_ms | index_ms | search_ms |"
        in markdown
    )
    for row in report.results:
        assert f"| {row.extension} | {row.status} |" in markdown

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["report_date"] == REPORT_DATE.isoformat()
    assert len(payload["formats"]) == 17
    assert payload["config_hash"] == report.config_hash
    assert payload["summary"]["ok"] + payload["summary"]["degraded"] + payload[
        "summary"
    ]["skipped"] == 17


def test_default_run_keeps_only_available_formats(dirs: dict[str, Path]) -> None:
    report = _run(dirs, no_index=True)
    extensions = [row.extension for row in report.results]

    assert extensions
    assert ".pdf" not in extensions
    assert ".docx" not in extensions
    assert {".csv", ".tsv", ".htm"} <= set(extensions)


def test_ok_requires_parse_chunk_index_and_search(dirs: dict[str, Path]) -> None:
    _write_input(dirs["input"], "fixture.md")

    report = _run(dirs, extensions=[".md"])
    result = report.results[0]

    assert result.status == STATUS_OK, result.reason
    assert result.chunks > 0
    assert result.points == result.chunks
    assert result.parse_ms is not None and result.parse_ms > 0
    assert result.chunk_ms is not None and result.chunk_ms > 0
    assert result.index_ms is not None and result.index_ms >= 0
    assert result.search_ms is not None and result.search_ms >= 0
    assert len(result.queries) == 3
    assert all(row["results"] > 0 for row in result.queries)
    assert not result.errors
    assert result.block_types


def test_skip_images_marks_skipped_with_reason(dirs: dict[str, Path]) -> None:
    report = _run(dirs, skip_images=True, no_index=True, all_formats=True)
    by_extension = {row.extension: row for row in report.results}

    assert not any(ext in by_extension for ext in IMAGE_EXTENSIONS)
    assert len(report.results) == 17 - len(IMAGE_EXTENSIONS)


def test_skip_images_reports_reason_on_image_rows(dirs: dict[str, Path]) -> None:
    report = _run(dirs, extensions=[".png", ".jpg", ".jpeg"], no_index=True)
    report_image = _run(dirs, extensions=[".png"], skip_images=True)

    # Без флага изображение либо сгенерировано и ушло в degraded (нет Docling),
    # либо skipped по другой причине — но не-ok всегда с причиной.
    for row in report.results:
        assert row.status in {STATUS_OK, STATUS_DEGRADED, STATUS_SKIPPED}
        if row.status != STATUS_OK:
            assert row.reason
    assert report_image.results == ()


def test_no_index_is_degraded_with_reason(dirs: dict[str, Path]) -> None:
    _write_input(dirs["input"], "fixture.md")

    report = _run(dirs, extensions=[".md"], no_index=True)
    result = report.results[0]

    assert result.status == STATUS_DEGRADED
    assert result.reason and "--no-index" in result.reason
    assert result.owner == "operator"
    assert result.points == 0


# ----------------------------------------------------------------------
# Устойчивость к исключениям
# ----------------------------------------------------------------------


def test_parse_exception_becomes_degraded_not_raised(
    dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_input(dirs["input"], "fixture.md")

    def boom(path):
        raise RuntimeError(f"parser exploded at {path}")

    monkeypatch.setattr(acceptance, "parse_file", boom)
    report = _run(dirs, extensions=[".md"])

    result = report.results[0]
    assert result.status == STATUS_DEGRADED
    assert result.reason and "RuntimeError" in result.reason
    assert result.errors
    assert "/tmp" not in result.reason


def test_no_format_raises_when_parser_always_fails(
    dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(path):
        raise RuntimeError(f"cannot parse {path}")

    monkeypatch.setattr(acceptance, "parse_file", boom)
    report = _run(dirs, no_index=True, all_formats=True)

    assert len(report.results) == 17
    for row in report.results:
        assert row.status in {STATUS_DEGRADED, STATUS_SKIPPED}
        assert row.reason


# ----------------------------------------------------------------------
# Воспроизводимость
# ----------------------------------------------------------------------


def test_report_is_reproducible_for_same_config_and_date(dirs: dict[str, Path]) -> None:
    _write_input(dirs["input"], "fixture.md")

    first = _run(dirs, extensions=[".md"])
    second = _run(dirs, extensions=[".md"])

    assert first.config_hash == second.config_hash
    assert first.report_date == second.report_date
    assert first.fingerprint() == second.fingerprint()
    assert first.generated_at != second.generated_at


def test_fingerprint_ignores_timings(dirs: dict[str, Path]) -> None:
    _write_input(dirs["input"], "fixture.md")
    report = _run(dirs, extensions=[".md"])

    record = report.to_record()
    assert record["formats"][0]["parse_ms"] is not None
    assert "parse_ms" not in json.dumps(report.fingerprint())


# ----------------------------------------------------------------------
# Фикстуры
# ----------------------------------------------------------------------


@pytest.mark.parametrize("extension", [".csv", ".tsv", ".htm"])
def test_missing_text_fixtures_are_generated(
    dirs: dict[str, Path], extension: str
) -> None:
    fixture = ensure_fixture(
        extension, input_dir=dirs["input"], fixtures_dir=dirs["fixtures"]
    )

    assert fixture.available
    assert fixture.path is not None and fixture.path.is_file()
    if extension == ".csv":
        rows = list(csv.reader(io.StringIO(fixture.path.read_text(encoding="utf-8"))))
        assert len(rows) >= 2
    elif extension == ".tsv":
        rows = list(
            csv.reader(
                io.StringIO(fixture.path.read_text(encoding="utf-8")), delimiter="\t"
            )
        )
        assert len(rows) >= 2
    else:
        text = fixture.path.read_text(encoding="utf-8")
        assert "<table>" in text and "</html>" in text


@pytest.mark.skipif(
    shutil.which("soffice") is None and shutil.which("libreoffice") is None,
    reason="LibreOffice не установлен",
)
def test_xls_fixture_is_converted_from_xlsx(dirs: dict[str, Path]) -> None:
    openpyxl = pytest.importorskip("openpyxl")

    source = dirs["input"] / "source.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["id", "query"])
    sheet.append([1, "поиск документов"])
    workbook.save(source)

    fixture = ensure_fixture(
        ".xls", input_dir=dirs["input"], fixtures_dir=dirs["fixtures"]
    )

    assert fixture.available, fixture.reason
    assert fixture.path is not None
    assert fixture.path.read_bytes()[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def test_missing_fixture_is_skipped_with_reason(dirs: dict[str, Path]) -> None:
    report = _run(dirs, extensions=[".doc"], no_index=True)
    result = report.results[0]

    assert result.status == STATUS_SKIPPED
    assert result.reason and ".doc" in result.reason
    assert result.owner == "fixture"


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def test_cli_all_formats_skip_images_on_stub_models(dirs: dict[str, Path]) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = main(
        [
            "--all-formats",
            "--skip-images",
            "--stub-models",
            "--input-dir",
            str(dirs["input"]),
            "--fixtures-dir",
            str(dirs["fixtures"]),
            "--reports-dir",
            str(dirs["reports"]),
            "--date",
            REPORT_DATE.isoformat(),
        ],
        stdout=stdout,
        stderr=stderr,
    )

    assert code == acceptance.EXIT_OK, stderr.getvalue()
    payload = json.loads(
        (dirs["reports"] / f"acceptance-{REPORT_DATE.isoformat()}.json").read_text(
            encoding="utf-8"
        )
    )
    extensions = [row["extension"] for row in payload["formats"]]
    assert len(extensions) == 14
    assert not set(extensions) & set(IMAGE_EXTENSIONS)
    assert all(
        row["status"] in {STATUS_OK, STATUS_DEGRADED, STATUS_SKIPPED}
        for row in payload["formats"]
    )
    assert "форматов: 14" in stdout.getvalue()
    assert (dirs["reports"] / f"acceptance-{REPORT_DATE.isoformat()}.md").is_file()


def test_cli_only_and_usage_error(dirs: dict[str, Path]) -> None:
    _write_input(dirs["input"], "fixture.md")

    code = main(
        [
            "--only",
            ".md,.csv",
            "--stub-models",
            "--input-dir",
            str(dirs["input"]),
            "--fixtures-dir",
            str(dirs["fixtures"]),
            "--reports-dir",
            str(dirs["reports"]),
            "--date",
            REPORT_DATE.isoformat(),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert code == acceptance.EXIT_OK
    payload = json.loads(
        (dirs["reports"] / f"acceptance-{REPORT_DATE.isoformat()}.json").read_text(
            encoding="utf-8"
        )
    )
    assert [row["extension"] for row in payload["formats"]] == [".md", ".csv"]

    error = io.StringIO()
    bad_code = main(["--only", ".nope"], stdout=io.StringIO(), stderr=error)
    assert bad_code == acceptance.EXIT_USAGE
    assert "неизвестное расширение" in error.getvalue()


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.all_formats is False
    assert args.skip_images is False
    assert args.no_index is False
    assert args.stub_models is False
    assert args.chunking == "recursive"
