"""Единый журнал инцидентов ``failures.jsonl`` (REQ-16, E3-T4).

Схема записи для **всех** стадий контура::

    {stage, document_id|question_id, error_type, message, run_id}

``stage`` — одна из :data:`FAILURE_STAGES`; ``document_id`` используется для
документных стадий (``extract``/``chunk``/``index``/``report``),
``question_id`` — для стадии ``query``. Журнал пополняется, а не
перезаписывается: старые строки (включая исторические записи E2 без
``stage``/``run_id``) остаются на месте и в исходном порядке.

Модуль лёгкий: только stdlib, :mod:`eval.io.jsonl` и очистка сообщений из
E2. Импорт не поднимает ``torch``/``qdrant_client`` (TECH-4).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError
from eval.io.jsonl import read_jsonl, write_jsonl

__all__ = [
    "FAILURE_STAGES",
    "append_failures",
    "count_by_stage",
    "failure_row",
    "read_failures",
    "stage_of",
]

#: Допустимые стадии журнала (REQ-16, E3-T4).
FAILURE_STAGES: Final[tuple[str, ...]] = (
    "extract",
    "chunk",
    "index",
    "query",
    "report",
)

#: Предел сообщения (совпадает с E2/E3-T2).
_MESSAGE_LIMIT: Final[int] = 2048


def failure_row(
    stage: str,
    *,
    error_type: str,
    message: object,
    run_id: str | None = None,
    document_id: str | None = None,
    question_id: str | None = None,
) -> dict[str, Any]:
    """Собирает запись журнала по единой схеме (новый ``dict``).

    Ровно один из ``document_id``/``question_id`` обязателен: документные
    стадии адресуют документ, стадия ``query`` — вопрос.

    Args:
        stage: стадия из :data:`FAILURE_STAGES`.
        error_type: короткий машинный тип ошибки.
        message: сообщение; абсолютные пути и трейсбеки вычищаются
            :func:`eval.datasets.extract.sanitize_message`.
        run_id: идентификатор прогона; для исторических записей допускается
            ``None``.
        document_id: документ инцидента (документные стадии).
        question_id: вопрос инцидента (``query``).

    Returns:
        Новый словарь ровно с полями схемы.

    Raises:
        EvalConfigError: неизвестная стадия или адресат задан неоднозначно.
    """
    if stage not in FAILURE_STAGES:
        raise EvalConfigError(
            f"unknown failure stage {stage!r}; expected one of: "
            + ", ".join(FAILURE_STAGES)
        )
    if (document_id is None) == (question_id is None):
        raise EvalConfigError(
            "failure row needs exactly one of document_id/question_id"
        )
    row: dict[str, Any] = {
        "stage": stage,
        "error_type": str(error_type),
        "message": sanitize_message(message, limit=_MESSAGE_LIMIT),
        "run_id": run_id,
    }
    if document_id is not None:
        row["document_id"] = str(document_id)
    else:
        row["question_id"] = str(question_id)
    return row


def read_failures(path: Path) -> tuple[dict[str, Any], ...]:
    """Читает журнал; отсутствующий файл — пустой кортеж (REQ-16)."""
    target = Path(path)
    if not target.is_file():
        return ()
    return read_jsonl(target)


def append_failures(
    path: Path, rows: Iterable[Mapping[str, Any]]
) -> int:
    """Дописывает записи, сохраняя все прежние строки и их порядок.

    Новые строки добавляются в порядке появления; дедупликация не выполняется
    (E3-T4). Запись атомарна: при сбое сериализации исходный файл не меняется.

    Args:
        path: ``failures.jsonl`` (каталог создаётся при необходимости).
        rows: новые записи (не мутируются).

    Returns:
        Итоговое число строк журнала.

    Raises:
        EvalDataError: существующий журнал битый или запись не удалась.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = read_failures(target)
    appended = tuple(dict(row) for row in rows)
    if not appended:
        return len(existing)
    return write_jsonl(target, (*existing, *appended))


def stage_of(row: Mapping[str, Any]) -> str:
    """Стадия записи с совместимостью с историческими строками E2.

    Записи E2-T2 (``extract``) писались до введения ``stage``: у них есть
    ``path``/``status`` и нет ``stage``. Такие строки считаются стадией
    ``extract`` — иначе счётчик в отчёте потерял бы реальный инцидент.
    Неизвестная строка получает ``unknown``.
    """
    stage = row.get("stage")
    if isinstance(stage, str) and stage in FAILURE_STAGES:
        return stage
    if "path" in row or "status" in row:
        return "extract"
    return "unknown"


def count_by_stage(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Счётчики ``failed`` по стадиям (все стадии присутствуют, включая 0)."""
    counts: dict[str, int] = {stage: 0 for stage in FAILURE_STAGES}
    for row in rows:
        stage = stage_of(row)
        counts[stage] = counts.get(stage, 0) + 1
    return counts
