"""Самопроверка матрицы AC-1…AC-11 (E5-T5).

Тест читает ``docs/eval/ac-matrix.md`` как данные: все 11 AC присутствуют
ровно по одному разу, у каждого непустой статус из допустимого набора и хотя
бы одна существующая ссылка на файл-доказательство.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

#: Корень репозитория: ``<root>/eval/tests/test_ac_matrix.py``.
ROOT = Path(__file__).resolve().parents[2]

#: Матрица приёмки.
MATRIX = ROOT / "docs" / "eval" / "ac-matrix.md"

#: Ожидаемые идентификаторы AC.
EXPECTED_AC = tuple(f"AC-{number}" for number in range(1, 12))

#: Допустимые статусы (первое слово статуса).
ALLOWED_STATUS_PREFIXES = ("выполнен", "недостижим")

#: Инлайновый код в Markdown.
CODE_RE = re.compile(r"`([^`]+)`")


def _matrix_rows() -> dict[str, tuple[str, str, str]]:
    """Разбирает таблицу матрицы: ``AC → (формулировка, статус, доказательство)``."""
    text = MATRIX.read_text(encoding="utf-8")
    rows: dict[str, tuple[str, str, str]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("| AC-"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 4:
            pytest.fail(f"строка матрицы должна иметь 4 колонки: {line!r}")
        ac, formulation, status, evidence = cells
        if ac in rows:
            pytest.fail(f"дубликат строки {ac}")
        rows[ac] = (formulation, status, evidence)
    return rows


def _existing_evidence_files(evidence: str) -> list[str]:
    """Возвращает существующие в репозитории файлы из backtick-ссылок."""
    found: list[str] = []
    for token in CODE_RE.findall(evidence):
        candidate = token.split("::", 1)[0].strip()
        if "/" not in candidate or candidate.startswith(("http://", "https://")):
            continue
        if (ROOT / candidate).is_file():
            found.append(candidate)
    return found


def test_matrix_covers_all_eleven_ac() -> None:
    """Все AC-1…AC-11 присутствуют в матрице ровно по одному разу."""
    assert MATRIX.is_file(), f"нет матрицы: {MATRIX}"
    rows = _matrix_rows()

    assert tuple(rows) == EXPECTED_AC
    assert len(rows) == 11


def test_every_ac_has_a_non_empty_allowed_status() -> None:
    """У каждого AC есть непустой статус из допустимого набора."""
    for ac, (_, status, _) in _matrix_rows().items():
        assert status, f"{ac}: пустой статус"
        assert status.startswith(ALLOWED_STATUS_PREFIXES), (
            f"{ac}: недопустимый статус {status!r}"
        )


def test_every_ac_has_existing_evidence_file() -> None:
    """У каждого AC есть хотя бы одна ссылка на существующий файл-доказательство."""
    for ac, (_, _, evidence) in _matrix_rows().items():
        assert evidence, f"{ac}: пустое доказательство"
        files = _existing_evidence_files(evidence)
        assert files, f"{ac}: нет существующей ссылки на файл в {evidence!r}"


def test_ac1_records_degraded_and_b_e1() -> None:
    """AC-1 фиксирует ``degraded``, 21 файл/10 форматов и недостижимость 14 форматов."""
    _, status, evidence = _matrix_rows()["AC-1"]

    assert status.startswith("выполнен с оговоркой")
    assert "degraded" in evidence
    assert "files_total=21" in evidence
    assert "formats_covered=10" in evidence
    assert "недостижим" in evidence
    assert "B-E1" in evidence
    assert "manifest.json" in evidence
