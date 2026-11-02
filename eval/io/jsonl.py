"""Атомарное чтение и запись JSONL/JSON (REQ-13, REQ-25, REQ-14).

Требования к артефактам прогона:

* JSONL — одна запись на строку, строгий UTF-8, пустые строки игнорируются;
  битая строка определяется по номеру строки (:class:`EvalDataError`);
* запись атомарна: данные готовятся в памяти, затем ``.tmp`` + ``os.replace``.
  Если сериализация упала, исходный файл остаётся нетронутым — частично
  записанный артефакт не может быть принят за результат прогона;
* ``NaN``/``Inf`` и несериализуемые объекты запрещены (``allow_nan=False``):
  в отчётах и ``run.json`` им не место.

Модуль импортируется без ``numpy``/``qdrant_client``/``torch`` (TECH-4).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from eval.errors import EvalDataError

__all__ = ["read_json", "read_jsonl", "write_json", "write_jsonl"]


def _basename(path: Path) -> str:
    """Имя файла для сообщений об ошибке (без полного пути и содержимого)."""
    return path.name


def _cleanup(tmp_name: str) -> None:
    """Удаляет временный файл, не маскируя исходное исключение."""
    try:
        os.unlink(tmp_name)
    except OSError:  # файла уже нет — это не ошибка очистки
        pass


def _atomic_write(path: Path, data: bytes) -> None:
    """Пишет ``data`` в ``path`` через временный файл в том же каталоге.

    ``os.replace`` в пределах одной файловой системы атомарен: читатель видит
    либо старую, либо новую версию целиком.

    Raises:
        EvalDataError: каталог недоступен или запись/замена не удалась.
    """
    target = Path(path)
    try:
        descriptor, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
    except OSError as exc:
        raise EvalDataError(
            f"cannot create temporary file next to {_basename(target)!r}"
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except OSError as exc:
        _cleanup(tmp_name)
        raise EvalDataError(
            f"cannot write {_basename(target)!r} atomically"
        ) from exc
    except BaseException:
        _cleanup(tmp_name)
        raise


def read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    """Читает JSONL в кортеж словарей.

    Пустые (проблемные) строки игнорируются. Возвращается именно ``tuple``,
    чтобы вызывающий код не мог случайно изменить прочитанные данные
    (AGENTS.md п.7).

    Args:
        path: файл JSONL.

    Returns:
        Кортеж объектов-записей в порядке файла.

    Raises:
        EvalDataError: файла нет, он не в UTF-8, строка — битый JSON или не
            объект. В сообщении — имя файла и номер строки, без содержимого.
    """
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8", errors="strict") as stream:
            lines = stream.readlines()
    except FileNotFoundError as exc:
        raise EvalDataError(f"jsonl file not found: {_basename(source)!r}") from exc
    except UnicodeDecodeError as exc:
        raise EvalDataError(
            f"jsonl file is not valid UTF-8: {_basename(source)!r}"
        ) from exc
    except OSError as exc:
        raise EvalDataError(f"cannot read {_basename(source)!r}") from exc

    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalDataError(
                f"invalid JSON at {_basename(source)}:{line_number}"
            ) from exc
        if not isinstance(value, dict):
            raise EvalDataError(
                f"JSONL row must be an object at {_basename(source)}:{line_number}"
            )
        rows.append(value)
    return tuple(rows)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Атомарно пишет JSONL; возвращает число записей.

    Все строки сериализуются в память до создания временного файла, поэтому
    ошибка сериализации (``NaN``, несериализуемый объект) гарантированно не
    трогает существующий файл.

    Args:
        path: целевой файл (каталог должен существовать).
        rows: итерируемое отображение-записей; вход не мутируется.

    Returns:
        Число записанных записей.

    Raises:
        EvalDataError: запись не является mapping, несериализуема либо не
            удалась запись на диск.
    """
    target = Path(path)
    rendered: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise EvalDataError(
                f"row {index} must be a mapping; got {type(row).__name__}"
            )
        try:
            # dict(row) — копия: входной объект не мутируется и не удерживается.
            rendered.append(
                json.dumps(dict(row), ensure_ascii=False, allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            raise EvalDataError(f"row {index} is not JSON serializable") from exc

    data = "".join(f"{line}\n" for line in rendered).encode("utf-8")
    _atomic_write(target, data)
    return len(rendered)


def write_json(path: Path, value: Any) -> None:
    """Атомарно пишет JSON с отступами (``run.json``, манифест, метрики).

    Ключи сортируются — артефакт детерминирован и диффится в git. ``NaN`` и
    ``Inf`` запрещены.

    Raises:
        EvalDataError: значение несериализуемо или запись не удалась; исходный
            файл при ошибке сериализации не меняется.
    """
    target = Path(path)
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise EvalDataError("value is not JSON serializable") from exc
    _atomic_write(target, f"{text}\n".encode("utf-8"))


def read_json(path: Path) -> Any:
    """Читает JSON-файл целиком (строгий UTF-8).

    Raises:
        EvalDataError: файла нет, он не в UTF-8, битый JSON или нечитаем.
    """
    source = Path(path)
    try:
        raw = source.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise EvalDataError(f"json file not found: {_basename(source)!r}") from exc
    except UnicodeDecodeError as exc:
        raise EvalDataError(
            f"json file is not valid UTF-8: {_basename(source)!r}"
        ) from exc
    except OSError as exc:
        raise EvalDataError(f"cannot read {_basename(source)!r}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EvalDataError(
            f"invalid JSON in {_basename(source)!r}"
        ) from exc
