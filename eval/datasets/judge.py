"""Вердикты judge'а и сборка принятых эталонов (REQ-4, REQ-5, RISK-3/RISK-10).

Judge — отдельный проход **после** генерации: он не переписывает вопросы и
не подгоняет ``answer_span`` (вход ``labels_raw/`` неизменяем), а фиксирует
для каждой строки вердикт ``accept|reject`` и, для отказа, машиночитаемую
причину из :data:`JUDGE_REASONS`.

Артефакты:

* ``labels_judged/<document_id>.jsonl`` — те же 12 полей REQ-4, что и во
  входе, но с заполненным ``judge_verdict``; отклонённые строки **остаются**
  (из них собирается ``labels_rejected.jsonl`` валидатора);
* ``labels_judge_report.jsonl`` — ``question_id``, ``verdict``,
  ``reason_code``, ``reason``, ``judge_model``, ``judged_at``; причина отказа
  не содержит текста документа и ограничена
  :data:`REASON_MAX_CHARS` символами в одну строку;
* ``labels.jsonl`` — только ``accept``, стабильный порядок
  ``(document_id, question_id)`` через
  :func:`eval.datasets.labels.write_labels`.

Модуль офлайн и детерминирован: никаких LLM-вызовов и сети (REQ-17); judge —
сам агент. Все входные объекты неизменяемы: новый вердикт даёт новый
:class:`~eval.datasets.labels.Label` через :func:`dataclasses.replace`
(AGENTS.md п.7).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from eval.datasets.labels import (
    LABELS_FILE,
    Label,
    label_from_row,
    label_to_row,
    write_labels,
)
from eval.errors import EvalDataError
from eval.io.jsonl import write_jsonl

__all__ = [
    "JUDGE_REASONS",
    "JUDGE_REPORT_FILE",
    "JUDGE_VERDICTS",
    "JUDGED_DIR",
    "REASON_MAX_CHARS",
    "REPORT_FIELDS",
    "JudgeDecision",
    "JudgedOutputs",
    "accepted_labels",
    "decision_from_row",
    "decision_to_row",
    "judged_labels",
    "write_judged",
]

#: Допустимые вердикты judge'а.
JUDGE_VERDICTS: Final[tuple[str, ...]] = ("accept", "reject")

#: Машиночитаемые причины отказа (стабильный список из задачи E2-T5b).
JUDGE_REASONS: Final[tuple[str, ...]] = (
    "span_missing",
    "span_not_in_parent",
    "not_answering",
    "answerable_without_context",
    "trivial",
    "wrong_type",
    "ambiguous",
    "duplicate",
    "format",
)

#: Подкаталог с вердиктами по документам внутри каталога данных.
JUDGED_DIR: Final[str] = "labels_judged"

#: Отчёт judge'а по всем вопросам (включая отклонённые).
JUDGE_REPORT_FILE: Final[str] = "labels_judge_report.jsonl"

#: Верхняя граница длины причины: короткая формулировка без текста документа.
REASON_MAX_CHARS: Final[int] = 200

#: Поля строки отчёта ровно в порядке задачи E2-T5b.
REPORT_FIELDS: Final[tuple[str, ...]] = (
    "question_id",
    "verdict",
    "reason_code",
    "reason",
    "judge_model",
    "judged_at",
)


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    """Вердикт judge'а по одному вопросу.

    ``accept`` не несёт причины (``reason_code is None``, ``reason == ""``);
    ``reject`` обязан иметь код из :data:`JUDGE_REASONS` и короткую причину
    в одну строку. Валидация в ``__post_init__`` не даёт записать
    противоречивую или раздутую строку в отчёт.
    """

    question_id: str
    verdict: str
    reason_code: str | None
    reason: str
    judge_model: str
    judged_at: str

    def __post_init__(self) -> None:
        for name in ("question_id", "verdict", "judge_model", "judged_at"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise EvalDataError(f"{name} must be a non-empty string")
        if self.verdict not in JUDGE_VERDICTS:
            raise EvalDataError(
                "verdict must be one of " + ", ".join(JUDGE_VERDICTS)
            )
        if not isinstance(self.reason, str):
            raise EvalDataError("reason must be a string")

        if self.verdict == "accept":
            if self.reason_code is not None:
                raise EvalDataError("accept must not carry reason_code")
            if self.reason:
                raise EvalDataError("accept must not carry reason")
            return

        if self.reason_code not in JUDGE_REASONS:
            raise EvalDataError(
                "reject reason_code must be one of " + ", ".join(JUDGE_REASONS)
            )
        if not self.reason.strip():
            raise EvalDataError("reject must carry a reason")
        if "\n" in self.reason or "\r" in self.reason:
            raise EvalDataError("reason must be a single line")
        if len(self.reason) > REASON_MAX_CHARS:
            raise EvalDataError(
                f"reason must be at most {REASON_MAX_CHARS} characters"
            )

    def to_row(self) -> dict[str, Any]:
        """Строка ``labels_judge_report.jsonl`` ровно с :data:`REPORT_FIELDS`."""
        return {
            "question_id": self.question_id,
            "verdict": self.verdict,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "judge_model": self.judge_model,
            "judged_at": self.judged_at,
        }


@dataclass(frozen=True, slots=True)
class JudgedOutputs:
    """Пути и счётчики записанных артефактов judge-прохода."""

    judged_dir: Path
    report_path: Path
    labels_path: Path
    judged: int
    accepted: int


def decision_to_row(decision: JudgeDecision) -> dict[str, Any]:
    """Вердикт → строка отчёта.

    Raises:
        TypeError: ``decision`` не :class:`JudgeDecision`.
    """
    if not isinstance(decision, JudgeDecision):
        raise TypeError(
            "decision must be JudgeDecision; "
            f"got {type(decision).__name__}"
        )
    return decision.to_row()


def decision_from_row(
    row: Mapping[str, Any], *, index: int | None = None
) -> JudgeDecision:
    """Сырая строка отчёта → :class:`JudgeDecision`.

    Args:
        row: строка ``labels_judge_report.jsonl``.
        index: номер строки (0-based) для сообщения об ошибке.

    Returns:
        Новый :class:`JudgeDecision` (вход не мутируется).

    Raises:
        TypeError: ``row`` не mapping.
        EvalDataError: нет обязательного поля или вердикт некорректен.
    """
    if not isinstance(row, Mapping):
        raise TypeError(f"decision row must be a mapping; got {type(row).__name__}")
    missing = [name for name in REPORT_FIELDS if name not in row]
    if missing:
        where = f" at row {index + 1}" if index is not None else ""
        raise EvalDataError(
            f"invalid judge decision{where}: missing fields: " + ", ".join(missing)
        )
    return JudgeDecision(
        question_id=str(row["question_id"]),
        verdict=str(row["verdict"]),
        reason_code=(
            None if row["reason_code"] is None else str(row["reason_code"])
        ),
        reason=str(row["reason"]),
        judge_model=str(row["judge_model"]),
        judged_at=str(row["judged_at"]),
    )


def _decisions_by_id(
    decisions: Iterable[JudgeDecision],
) -> dict[str, JudgeDecision]:
    """Индекс вердиктов по ``question_id`` без дублей.

    Raises:
        TypeError: элемент не :class:`JudgeDecision`.
        EvalDataError: один ``question_id`` встречается дважды.
    """
    index: dict[str, JudgeDecision] = {}
    for decision in decisions:
        if not isinstance(decision, JudgeDecision):
            raise TypeError(
                "decisions must contain JudgeDecision; "
                f"got {type(decision).__name__}"
            )
        if decision.question_id in index:
            raise EvalDataError(
                f"duplicate judge decision for {decision.question_id!r}"
            )
        index[decision.question_id] = decision
    return index


def judged_labels(
    labels: Iterable[Label | Mapping[str, Any]],
    decisions: Iterable[JudgeDecision],
) -> tuple[Label, ...]:
    """Проставляет ``judge_verdict`` из вердиктов, не меняя вход.

    Требует взаимно однозначного соответствия: каждому эталону — ровно один
    вердикт, лишних вердиктов нет. Иначе легко перепутать вопросы местами и
    получить «принятый» эталон без заключения.

    Args:
        labels: :class:`Label` или сырые строки ``labels_raw/*.jsonl``.
        decisions: вердикты judge'а.

    Returns:
        Новые :class:`Label` в порядке ``(document_id, question_id)``;
        ``judge_verdict`` заменён, остальные поля — из входа.

    Raises:
        TypeError: элемент ``labels``/``decisions`` неверного типа.
        EvalDataError: битая строка эталона, дубль ``question_id``,
            отсутствующий или лишний вердикт.
    """
    by_id = _decisions_by_id(decisions)

    result: list[Label] = []
    seen: set[str] = set()
    for index, item in enumerate(labels):
        if isinstance(item, Label):
            label = item
        elif isinstance(item, Mapping):
            label = label_from_row(item, index=index)
        else:
            raise TypeError(
                "labels must contain Label or mapping; "
                f"got {type(item).__name__}"
            )
        if label.question_id in seen:
            raise EvalDataError(
                f"duplicate question_id {label.question_id!r}"
            )
        seen.add(label.question_id)

        decision = by_id.get(label.question_id)
        if decision is None:
            raise EvalDataError(
                f"missing judge decision for {label.question_id!r}"
            )
        result.append(replace(label, judge_verdict=decision.verdict))

    unknown = sorted(set(by_id) - seen)
    if unknown:
        raise EvalDataError(
            "judge decision without label: " + ", ".join(unknown)
        )
    result.sort(key=lambda label: (label.document_id, label.question_id))
    return tuple(result)


def accepted_labels(judged: Iterable[Label]) -> tuple[Label, ...]:
    """Только ``judge_verdict == "accept"`` в порядке ``(document_id, question_id)``.

    Raises:
        TypeError: элемент не :class:`Label`.
    """
    accepted: list[Label] = []
    for label in judged:
        if not isinstance(label, Label):
            raise TypeError(f"judged must contain Label; got {type(label).__name__}")
        if label.judge_verdict == "accept":
            accepted.append(label)
    accepted.sort(key=lambda label: (label.document_id, label.question_id))
    return tuple(accepted)


def write_judged(
    out_dir: Path,
    judged: Iterable[Label],
    decisions: Iterable[JudgeDecision],
) -> JudgedOutputs:
    """Пишет артефакты judge-прохода в каталог данных.

    Создаются (перезаписываются) ``labels_judged/<document_id>.jsonl``,
    ``labels_judge_report.jsonl`` и ``labels.jsonl``. Данные пишутся атомарно
    (:mod:`eval.io.jsonl`), порядок строк детерминирован, поэтому повторный
    проход даёт байт-в-байт те же файлы.

    Args:
        out_dir: каталог данных (``eval/datasets/local``).
        judged: результат :func:`judged_labels` (все строки, включая reject).
        decisions: те же вердикты, что подали в :func:`judged_labels`.

    Returns:
        :class:`JudgedOutputs` с путями и числом строк.

    Raises:
        TypeError: неверный тип аргумента.
        EvalDataError: вердикт не найден, повторён или запись не удалась.
    """
    by_id = _decisions_by_id(decisions)

    rows: list[Label] = []
    for item in judged:
        if not isinstance(item, Label):
            raise TypeError(
                f"judged must contain Label; got {type(item).__name__}"
            )
        if item.question_id not in by_id:
            raise EvalDataError(
                f"missing judge decision for {item.question_id!r}"
            )
        rows.append(item)
    rows.sort(key=lambda label: (label.document_id, label.question_id))

    target = Path(out_dir)
    judged_dir = target / JUDGED_DIR
    judged_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[Label]] = {}
    for label in rows:
        grouped.setdefault(label.document_id, []).append(label)
    for document_id in sorted(grouped):
        write_jsonl(
            judged_dir / f"{document_id}.jsonl",
            [label_to_row(label) for label in grouped[document_id]],
        )

    report_rows = [
        by_id[label.question_id].to_row()
        for label in sorted(rows, key=lambda item: item.question_id)
    ]
    report_path = target / JUDGE_REPORT_FILE
    write_jsonl(report_path, report_rows)

    accepted = accepted_labels(rows)
    labels_path = target / LABELS_FILE
    write_labels(labels_path, accepted)

    return JudgedOutputs(
        judged_dir=judged_dir,
        report_path=report_path,
        labels_path=labels_path,
        judged=len(rows),
        accepted=len(accepted),
    )
