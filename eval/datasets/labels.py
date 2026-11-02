"""Схема эталонов ``labels.jsonl`` и их сериализация (REQ-4, REQ-5).

Эталон — ровно 12 полей ТЗ REQ-4::

    question_id, document_id, parent_ids, question, answer_span,
    question_type, source_sha256, labeler_model, judge_model,
    judge_verdict, prompt_hash, created_at

:class:`Label` — ``frozen``/``slots`` dataclass: изменение допускается только
через :func:`dataclasses.replace` (AGENTS.md п.7). ``parent_ids`` приводятся к
кортежу на создании, чтобы прочитанный эталон нельзя было изменить на месте.

Здесь живёт только **структурная** проверка строки (:func:`schema_problem`):
типы, непустые строки, ``question_type`` из :data:`QUESTION_TYPES`, формат
``source_sha256``, состав ``parent_ids``. Проверки против корпуса (существование
родителя, вхождение ``answer_span``, дубли вопросов) — в
:mod:`eval.datasets.validate`.

Запись атомарна и детерминирована: строки сортируются по
``(document_id, question_id)``. ``load_labels`` строгий — битая строка даёт
:class:`~eval.errors.EvalDataError` с номером строки/``question_id`` и без
содержимого документа. Валидатор CLI читает сырые строки через
``read_jsonl``, чтобы невалидные эталоны попадали в ``labels_rejected.jsonl``,
а не роняли разбор.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalDataError
from eval.io.jsonl import read_jsonl, write_jsonl
from eval.text.normalize import normalize

__all__ = [
    "LABELS_FILE",
    "LABELS_REQUIRED_FIELDS",
    "QUESTION_TYPES",
    "REJECTED_FILE",
    "Label",
    "label_from_row",
    "label_to_row",
    "load_labels",
    "schema_problem",
    "write_labels",
]

#: Основной артефакт принятых эталонов внутри каталога данных.
LABELS_FILE: Final[str] = "labels.jsonl"

#: Артефакт отклонённых эталонов с причиной отказа (REQ-5).
REJECTED_FILE: Final[str] = "labels_rejected.jsonl"

#: Допустимые типы вопросов (REQ-4: 3 ``text`` / 1 ``table`` / 1 ``multi_section``).
QUESTION_TYPES: Final[tuple[str, ...]] = ("text", "table", "multi_section")

#: Поля эталона ровно в порядке ТЗ REQ-4. Изменение состава — смена схемы.
LABELS_REQUIRED_FIELDS: Final[tuple[str, ...]] = (
    "question_id",
    "document_id",
    "parent_ids",
    "question",
    "answer_span",
    "question_type",
    "source_sha256",
    "labeler_model",
    "judge_model",
    "judge_verdict",
    "prompt_hash",
    "created_at",
)

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class Label:
    """Один эталонный вопрос (REQ-4) — неизменяемый снимок строки JSONL.

    ``parent_ids`` — кортеж ``str | None``. ``None`` означает документную
    единицу: ``answer_span`` проверяется по всем чанкам документа в порядке
    ``sequence`` (ТЗ §2, ADR-008). Смешивать ``None`` и секции в одном
    вопросе нельзя — это делает проверку span неоднозначной.
    """

    question_id: str
    document_id: str
    parent_ids: tuple[str | None, ...]
    question: str
    answer_span: str
    question_type: str
    source_sha256: str
    labeler_model: str
    judge_model: str
    judge_verdict: str
    prompt_hash: str
    created_at: str

    def __post_init__(self) -> None:
        # Только нормализация контейнера: полная проверка схемы живёт в
        # ``schema_problem``, чтобы её можно было применить и к сырым строкам.
        if isinstance(self.parent_ids, (str, bytes)):
            raise TypeError("parent_ids must be a sequence, not a string")
        object.__setattr__(self, "parent_ids", tuple(self.parent_ids))


def label_to_row(label: Label) -> dict[str, Any]:
    """Эталон → строка JSONL ровно из :data:`LABELS_REQUIRED_FIELDS`.

    ``parent_ids`` остаётся кортежем: ``json.dumps`` сериализует его как
    массив, а порядок полей в ``dict`` совпадает с порядком ТЗ.

    Raises:
        TypeError: ``label`` не :class:`Label`.
    """
    if not isinstance(label, Label):
        raise TypeError(f"label must be Label; got {type(label).__name__}")
    return {name: getattr(label, name) for name in LABELS_REQUIRED_FIELDS}


def schema_problem(row: object) -> str | None:
    """Структурная проблема строки эталона или ``None``.

    Возвращает короткое описание **без значений** полей (Security NFR):
    только имя поля и требование. Проверяются:

    * строка — mapping со всеми :data:`LABELS_REQUIRED_FIELDS`;
    * все поля кроме ``parent_ids`` — непустые строки;
    * ``question_type`` из :data:`QUESTION_TYPES`;
    * ``source_sha256`` — 64 hex-символа в нижнем регистре;
    * ``parent_ids`` — непустая последовательность ``str | None`` без дублей
      и без смешения ``None`` с секциями;
    * ``question``/``answer_span`` содержат буквы или цифры после
      :func:`eval.text.normalize.normalize` (иначе проверки вырождаются).

    Args:
        row: сырая строка JSONL или :func:`label_to_row` от :class:`Label`.

    Returns:
        ``None`` для валидной структуры, иначе причина.
    """
    if not isinstance(row, Mapping):
        return "label row must be an object"
    missing = [name for name in LABELS_REQUIRED_FIELDS if name not in row]
    if missing:
        return "missing required fields: " + ", ".join(missing)

    for name in LABELS_REQUIRED_FIELDS:
        if name == "parent_ids":
            continue
        value = row[name]
        if not isinstance(value, str) or not value.strip():
            return f"{name} must be a non-empty string"

    if row["question_type"] not in QUESTION_TYPES:
        return "question_type must be one of " + ", ".join(QUESTION_TYPES)
    if not _SHA256_RE.fullmatch(row["source_sha256"]):
        return "source_sha256 must be 64 lowercase hex characters"

    parents = row["parent_ids"]
    if isinstance(parents, (str, bytes)) or not isinstance(parents, Sequence):
        return "parent_ids must be a list of parent ids"
    if not parents:
        return "parent_ids must not be empty"
    has_none = False
    has_section = False
    for value in parents:
        if value is None:
            has_none = True
            continue
        if not isinstance(value, str) or not value.strip():
            return "parent_ids must contain non-empty strings or null"
        has_section = True
    if has_none and has_section:
        return "parent_ids must not mix null and section ids"
    if len(set(parents)) != len(parents):
        return "parent_ids must not contain duplicates"

    if not normalize(row["question"]):
        return "question must contain alphanumeric characters"
    if not normalize(row["answer_span"]):
        return "answer_span must contain alphanumeric characters"
    return None


def label_from_row(row: Mapping[str, Any], *, index: int | None = None) -> Label:
    """Сырая строка → :class:`Label` со строгой проверкой схемы.

    Args:
        row: строка JSONL (mapping); вход не мутируется.
        index: номер строки (0-based) для сообщения об ошибке.

    Returns:
        Новый :class:`Label`; ``parent_ids`` — кортеж.

    Raises:
        TypeError: ``row`` не mapping.
        EvalDataError: структурная проблема (``schema_problem``).
    """
    if not isinstance(row, Mapping):
        raise TypeError(f"label row must be a mapping; got {type(row).__name__}")
    problem = schema_problem(row)
    if problem is not None:
        question_id = row.get("question_id")
        where = (
            f" {question_id!r}"
            if isinstance(question_id, str) and question_id.strip()
            else (f" at row {index + 1}" if index is not None else "")
        )
        raise EvalDataError(f"invalid label{where}: {problem}")
    return Label(
        question_id=str(row["question_id"]),
        document_id=str(row["document_id"]),
        parent_ids=tuple(row["parent_ids"]),
        question=str(row["question"]),
        answer_span=str(row["answer_span"]),
        question_type=str(row["question_type"]),
        source_sha256=str(row["source_sha256"]),
        labeler_model=str(row["labeler_model"]),
        judge_model=str(row["judge_model"]),
        judge_verdict=str(row["judge_verdict"]),
        prompt_hash=str(row["prompt_hash"]),
        created_at=str(row["created_at"]),
    )


def load_labels(path: Path) -> tuple[Label, ...]:
    """Читает ``labels.jsonl`` в кортеж эталонов (строгий разбор).

    Args:
        path: файл JSONL.

    Returns:
        Кортеж :class:`Label` в порядке файла (пустой файл — пустой кортеж).

    Raises:
        EvalDataError: файла нет/не UTF-8/битый JSON (из ``read_jsonl``) или
            строка не проходит схему.
    """
    rows = read_jsonl(Path(path))
    return tuple(
        label_from_row(row, index=index) for index, row in enumerate(rows)
    )


def write_labels(path: Path, labels: Iterable[Label]) -> int:
    """Атомарно пишет эталоны в стабильном порядке ``(document_id, question_id)``.

    Порядок фиксирован, чтобы повторная валидация давала байт-в-байт тот же
    артефакт (REQ-14). Для одинаковой пары ключей сохраняется порядок входа
    (``sort`` стабилен).

    Args:
        path: целевой файл; родительские каталоги создаются.
        labels: эталоны (или строки, приводимые :func:`label_from_row`).

    Returns:
        Число записанных строк.

    Raises:
        TypeError: элемент не :class:`Label` и не mapping.
        EvalDataError: строка не проходит схему или запись не удалась.
    """
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(labels):
        if isinstance(item, Label):
            rows.append(label_to_row(item))
        elif isinstance(item, Mapping):
            rows.append(label_to_row(label_from_row(item, index=index)))
        else:
            raise TypeError(
                "labels must contain Label or mapping; "
                f"got {type(item).__name__}"
            )
    rows.sort(key=lambda row: (str(row["document_id"]), str(row["question_id"])))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return write_jsonl(target, rows)
