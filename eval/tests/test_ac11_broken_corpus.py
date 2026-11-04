"""AC-11: битый файл в temp-корпусе не прерывает прогон (REQ-16).

Интеграционный тест проходит путь ``manifest → extract → chunk`` через CLI на
временном корпусе (``input/`` не трогается): один документ пустой и падает на
извлечении, два остальных должны быть извлечены, порезаны на чанки и попасть
в пересчитанное покрытие ``integrity_summary.json``.

Проверки:
* процесс завершается кодом 0 на каждой стадии;
* в ``failures.jsonl`` ровно одна запись про битый файл;
* покрытие пересчитано: ``failed_documents=1``, ``documents=2``,
  ``rows_total`` соответствует двум ok-документам и двум чанкерам;
* остальные документы оценены — у них есть строки целостности.
"""

from __future__ import annotations

import csv
from pathlib import Path

from eval.cli import main as cli_main
from eval.io.jsonl import read_json, read_jsonl

#: Два валидных текстовых файла и один пустой: ``empty_file`` — ожидаемая
#: ошибка извлечения, не требующая dedoc-стека для диагностики.
GOOD_ONE = ("good-one.txt", "Первый документ: тестовый текст для чанкинга.\n")
GOOD_TWO = ("good-two.txt", "Второй документ: ещё немного текста.\n")
BROKEN = ("broken.txt", "")


def _write_corpus(root: Path) -> None:
    for name, payload in (GOOD_ONE, GOOD_TWO, BROKEN):
        (root / name).write_text(payload, encoding="utf-8")


def test_broken_file_keeps_run_code_zero_and_recomputes_coverage(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)
    manifest_path = tmp_path / "manifest.json"
    out = tmp_path / "local"

    assert (
        cli_main(
            [
                "manifest",
                "--input",
                str(corpus),
                "--out",
                str(manifest_path),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "extract",
                "--manifest",
                str(manifest_path),
                "--out",
                str(out),
                "--corpus",
                str(corpus),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "chunk",
                "--manifest",
                str(manifest_path),
                "--out",
                str(out),
            ]
        )
        == 0
    )

    manifest = read_json(manifest_path)
    broken_id = next(
        document["document_id"]
        for document in manifest["documents"]
        if document["path"] == BROKEN[0]
    )

    failures = read_jsonl(out / "failures.jsonl")
    assert len(failures) == 1
    assert failures[0]["document_id"] == broken_id
    assert failures[0]["error_type"] == "empty_file"

    summary = read_json(out / "integrity_summary.json")
    assert summary["failed_documents"] == 1
    assert summary["failed_document_ids"] == [broken_id]
    assert summary["documents"] == 2
    assert summary["failed_by_format"] == {"txt": 1}
    assert summary["missing_artifacts"] == []
    # Два ok-документа × два чанкера — покрытие пересчитано по фактическим
    # артефактам, а не по числу файлов в корпусе.
    assert summary["rows_total"] == 4
    for chunker in ("recursive", "token"):
        aggregate = summary["by_chunker"][chunker]
        assert aggregate["documents"] == 2
        assert aggregate["failed_documents"] == 1
        assert aggregate["chunks_total"] > 0

    # Остальные документы оценены: метрики целостности посчитаны по каждому.
    with (out / "integrity.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    scored = {row["document_id"] for row in rows}
    assert len(scored) == 2
    assert broken_id not in scored
    assert len(rows) == 4
