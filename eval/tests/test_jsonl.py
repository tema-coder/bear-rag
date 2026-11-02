"""Тесты атомарного JSONL/JSON I/O (REQ-13, REQ-25)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl, write_json, write_jsonl


def _tmp_files(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir())


# --- JSONL -----------------------------------------------------------------


def test_write_read_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    rows = ({"question_id": "q1", "text": "Ёлка"}, {"question_id": "q2", "text": "a b"})
    assert write_jsonl(path, rows) == 2
    assert path.read_text(encoding="utf-8") == (
        '{"question_id": "q1", "text": "Ёлка"}\n'
        '{"question_id": "q2", "text": "a b"}\n'
    )
    loaded = read_jsonl(path)
    assert isinstance(loaded, tuple)
    assert loaded == tuple(rows)


def test_write_jsonl_returns_zero_for_empty_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    assert write_jsonl(path, ()) == 0
    assert read_jsonl(path) == ()


def test_read_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "sparse.jsonl"
    path.write_text('\n\n{"a": 1}\n   \n\t\n{"b": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == ({"a": 1}, {"b": 2})


def test_read_jsonl_reports_line_number_for_broken_line(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text('{"a": 1}\n{"a": }\n{"c": 3}\n', encoding="utf-8")
    with pytest.raises(EvalDataError) as info:
        read_jsonl(path)
    assert "broken.jsonl:2" in str(info.value)


def test_read_jsonl_rejects_non_object_row(tmp_path: Path) -> None:
    path = tmp_path / "array.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(EvalDataError) as info:
        read_jsonl(path)
    assert "array.jsonl:1" in str(info.value)


def test_read_jsonl_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bad_utf8.jsonl"
    path.write_bytes(b'{"a": 1}\n\xff\xfe\n')
    with pytest.raises(EvalDataError):
        read_jsonl(path)


def test_read_jsonl_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError):
        read_jsonl(tmp_path / "absent.jsonl")


def test_read_jsonl_on_directory_is_data_error(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError):
        read_jsonl(tmp_path)


def test_write_jsonl_atomic_on_serialization_error(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    original = '{"kept": true}\n'
    path.write_text(original, encoding="utf-8")

    with pytest.raises(EvalDataError):
        write_jsonl(path, [{"ok": 1}, {"bad": float("nan")}])

    assert path.read_text(encoding="utf-8") == original
    # Ни временных файлов, ни частично записанных строк.
    assert _tmp_files(tmp_path) == ["results.jsonl"]


def test_write_jsonl_rejects_non_mapping_row(tmp_path: Path) -> None:
    rows = [["not", "a", "mapping"]]  # type: ignore[list-item]
    with pytest.raises(EvalDataError):
        write_jsonl(tmp_path / "rows.jsonl", rows)


def test_write_jsonl_does_not_mutate_rows(tmp_path: Path) -> None:
    rows = [{"b": 1, "a": 2}, {"text": "Ёлка"}]
    snapshot = [dict(row) for row in rows]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    assert rows == snapshot


def test_write_jsonl_success_leaves_no_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [{"a": 1}])
    assert _tmp_files(tmp_path) == ["out.jsonl"]


def test_write_jsonl_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError):
        write_jsonl(tmp_path / "absent" / "out.jsonl", [{"a": 1}])


def test_write_jsonl_cleans_temp_when_replace_fails(tmp_path: Path) -> None:
    """Цель — каталог: os.replace падает, временный файл убирается."""
    target = tmp_path / "out.jsonl"
    target.mkdir()
    with pytest.raises(EvalDataError):
        write_jsonl(target, [{"a": 1}])
    assert _tmp_files(tmp_path) == ["out.jsonl"]
    assert target.is_dir()


# --- JSON ------------------------------------------------------------------


def test_write_read_json_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    value = {"run_id": "20261102T030405Z-01234567", "config": {"seed": 42}, "ё": True}
    write_json(path, value)
    assert path.read_text(encoding="utf-8") == (
        '{\n  "config": {\n    "seed": 42\n  },\n'
        '  "run_id": "20261102T030405Z-01234567",\n  "ё": true\n}\n'
    )
    assert read_json(path) == value
    assert json.loads(path.read_text(encoding="utf-8")) == value


def test_write_json_atomic_on_nan(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    original = '{"kept": true}\n'
    path.write_text(original, encoding="utf-8")
    with pytest.raises(EvalDataError):
        write_json(path, {"value": float("inf")})
    assert path.read_text(encoding="utf-8") == original
    assert _tmp_files(tmp_path) == ["run.json"]


def test_write_json_does_not_mutate_value(tmp_path: Path) -> None:
    value = {"b": [1, {"c": 2}], "a": "Ёлка"}
    snapshot = json.dumps(value, sort_keys=True, ensure_ascii=False)
    write_json(tmp_path / "value.json", value)
    assert json.dumps(value, sort_keys=True, ensure_ascii=False) == snapshot


def test_read_json_invalid(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvalDataError):
        read_json(path)


def test_read_json_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError):
        read_json(tmp_path / "absent.json")


def test_read_json_on_directory_is_data_error(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError):
        read_json(tmp_path)


def test_read_json_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bad_utf8.json"
    path.write_bytes(b'{"a": 1}\xff')
    with pytest.raises(EvalDataError):
        read_json(path)
