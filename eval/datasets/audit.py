"""Аудит эталонов владельцем: выборка 10% и согласие с judge (REQ-26).

Аудит — ручной шаг: харнесс только детерминированно выбирает вопросы и
считает согласие. Никаких LLM-вызовов и сети.

* :func:`sample_audit` — ``ceil(fraction × N)`` вопросов (минимум 1) с
  фиксированным ``seed=42``; порядок результата стабилен
  ``(document_id, question_id)``, поэтому повторный запуск даёт тот же набор;
* ``labels_audit.jsonl`` — строки
  ``{question_id, auditor, verdict, comment, audited_at}``. Шаблон пишется с
  ``auditor="owner"``, пустыми ``verdict``/``comment``/``audited_at``;
  существующие вердикты при повторной генерации сохраняются;
* :func:`audit_agreement` — доля ``agree`` среди строк с вердиктом
  ``agree|disagree|fix`` (``fix`` — расхождение). Пустой набор аудита даёт
  ``0.0``; вызывающий отличает «не аудировано» через
  :func:`audited_count` и не помечает прогон ``labels_unreliable``.

Порог :data:`AUDIT_AGREEMENT_THRESHOLD` (0.9) — REQ-26: ниже него
:attr:`eval.datasets.validate.ValidationReport.labels_unreliable` = ``True``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from eval.datasets.labels import Label
from eval.errors import EvalDataError
from eval.io.jsonl import read_jsonl, write_jsonl

__all__ = [
    "AUDIT_AGREEMENT_THRESHOLD",
    "AUDIT_AUDITOR",
    "AUDIT_VERDICTS",
    "audit_agreement",
    "audit_template",
    "audited_count",
    "load_audit",
    "sample_audit",
    "sample_size",
    "write_audit_template",
]

#: Порог согласия REQ-26: расхождение >10% (согласие <0.9) — пересмотр промпта.
AUDIT_AGREEMENT_THRESHOLD: Final[float] = 0.9

#: Кто проводит ручной аудит (REQ-26 — владелец).
AUDIT_AUDITOR: Final[str] = "owner"

#: Допустимые вердикты аудита. ``fix`` считается расхождением.
AUDIT_VERDICTS: Final[tuple[str, ...]] = ("agree", "disagree", "fix")

#: Ключи строки ``labels_audit.jsonl``.
AUDIT_FIELDS: Final[tuple[str, ...]] = (
    "question_id",
    "auditor",
    "verdict",
    "comment",
    "audited_at",
)


def sample_size(total: int, fraction: float = 0.10) -> int:
    """Размер выборки: ``ceil(fraction × total)``, минимум 1 для непустого входа.

    Args:
        total: число принятых эталонов.
        fraction: доля выборки в ``(0, 1]`` (REQ-26 — 0.10).

    Returns:
        ``0`` для ``total <= 0``, иначе ``max(1, ceil(total × fraction))``.

    Raises:
        TypeError: ``total`` не int или ``fraction`` не число.
        ValueError: ``fraction`` вне ``(0, 1]``.
    """
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError("total must be int")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise TypeError("fraction must be a number")
    value = float(fraction)
    if not 0.0 < value <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if total <= 0:
        return 0
    return max(1, math.ceil(total * value))


def sample_audit(
    labels: Iterable[Label], fraction: float = 0.10, seed: int = 42
) -> tuple[Label, ...]:
    """Детерминированная выборка для ручного аудита (REQ-26).

    Вопросы сортируются по ``(document_id, question_id)`` до сэмплирования:
    результат не зависит от порядка файла. ``random.Random(seed).sample``
    воспроизводим между процессами при том же Python.

    Args:
        labels: принятые эталоны.
        fraction: доля выборки (по умолчанию 10%).
        seed: seed генератора (REQ-26/REQ-14 — 42).

    Returns:
        Кортеж выбранных эталонов в порядке ``(document_id, question_id)``;
        пустой вход — пустой кортеж.

    Raises:
        TypeError: элемент не :class:`Label` или ``seed`` не int.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be int")
    ordered = sorted(
        labels, key=lambda label: (label.document_id, label.question_id)
    )
    for label in ordered:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
    size = sample_size(len(ordered), fraction)
    if size == 0:
        return ()
    picked = random.Random(seed).sample(ordered, size)
    return tuple(
        sorted(picked, key=lambda label: (label.document_id, label.question_id))
    )


def audit_template(labels: Iterable[Label]) -> tuple[dict[str, str], ...]:
    """Пустой шаблон строк аудита для выбранных вопросов (REQ-26).

    ``verdict``/``comment``/``audited_at`` пусты — их заполняет владелец.
    """
    rows: list[dict[str, str]] = []
    for label in labels:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
        rows.append(
            {
                "question_id": label.question_id,
                "auditor": AUDIT_AUDITOR,
                "verdict": "",
                "comment": "",
                "audited_at": "",
            }
        )
    return tuple(rows)


def audited_count(audit_rows: Iterable[Mapping[str, Any]]) -> int:
    """Сколько строк аудита заполнено (вердикт из :data:`AUDIT_VERDICTS`).

    Raises:
        TypeError: строка не mapping.
    """
    count = 0
    for row in audit_rows:
        if not isinstance(row, Mapping):
            raise TypeError(
                "audit rows must be mappings; "
                f"got {type(row).__name__}"
            )
        if row.get("verdict") in AUDIT_VERDICTS:
            count += 1
    return count


def audit_agreement(audit_rows: Iterable[Mapping[str, Any]]) -> float:
    """Доля ``agree`` среди заполненных строк аудита (REQ-26).

    Строки с пустым/неизвестным вердиктом (шаблон) игнорируются. ``fix``
    считается расхождением. Если аудированных строк нет, возвращается ``0.0``
    (значение неопределено); вызывающий проверяет :func:`audited_count`,
    прежде чем поднимать флаг ``labels_unreliable``.

    Raises:
        TypeError: строка не mapping.
    """
    rows = tuple(audit_rows)
    total = audited_count(rows)
    if total == 0:
        return 0.0
    agree = sum(1 for row in rows if row.get("verdict") == "agree")
    return agree / total


def load_audit(path: Path) -> tuple[Mapping[str, Any], ...]:
    """Читает ``labels_audit.jsonl``; отсутствие файла — пустой кортеж.

    Raises:
        EvalDataError: файл не UTF-8/битый JSON (из ``read_jsonl``).
    """
    target = Path(path)
    if not target.is_file():
        return ()
    return read_jsonl(target)


def write_audit_template(
    path: Path, labels: Iterable[Label]
) -> int:
    """Пишет ``labels_audit.jsonl``: шаблон + сохранённые вердикты.

    Существующие строки переиспользуются по ``question_id``: повторный запуск
    не стирает ручной аудит. Строки, которых нет в текущей выборке,
    отбрасываются — файл всегда соответствует актуальному набору эталонов.

    Args:
        path: целевой JSONL.
        labels: выбранные вопросы (см. :func:`sample_audit`).

    Returns:
        Число записанных строк.

    Raises:
        TypeError: элемент не :class:`Label`.
        EvalDataError: запись не удалась.
    """
    existing: dict[str, Mapping[str, Any]] = {}
    target = Path(path)
    if target.is_file():
        try:
            for row in read_jsonl(target):
                question_id = row.get("question_id")
                if isinstance(question_id, str) and question_id:
                    existing[question_id] = row
        except EvalDataError:
            existing = {}

    ordered = sorted(
        labels, key=lambda label: (label.document_id, label.question_id)
    )
    rows: list[Mapping[str, Any]] = []
    for label in ordered:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
        rows.append(
            existing.get(
                label.question_id,
                {
                    "question_id": label.question_id,
                    "auditor": AUDIT_AUDITOR,
                    "verdict": "",
                    "comment": "",
                    "audited_at": "",
                },
            )
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    return write_jsonl(target, rows)
