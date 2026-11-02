"""Тесты judge-прохода: вердикты, отчёт и сборка ``labels.jsonl`` (REQ-4/REQ-5).

Проверки офлайн и на синтетике: ни корпуса, ни сети, ни LLM. Тесты фиксируют
инварианты immutability (вердикт не меняет входной :class:`Label`), взаимно
однозначное соответствие «эталон ↔ вердикт», машиночитаемые причины отказа,
стабильный порядок и детерминизм записи артефактов.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.datasets.judge import (
    JUDGE_REASONS,
    JUDGE_REPORT_FILE,
    JUDGED_DIR,
    REASON_MAX_CHARS,
    REPORT_FIELDS,
    JudgeDecision,
    accepted_labels,
    decision_from_row,
    decision_to_row,
    judged_labels,
    write_judged,
)
from eval.datasets.labels import (
    LABELS_REQUIRED_FIELDS,
    Label,
    label_to_row,
    load_labels,
    schema_problem,
)
from eval.errors import EvalDataError
from eval.io.jsonl import read_jsonl

DOC_A = "doc-a"
DOC_B = "doc-b"
SHA_A = "a" * 64
SHA_B = "b" * 64
AT = "2026-11-02T21:30:00Z"
MODEL = "coder:deepseek-v4.1-flash"


def _label(
    question_id: str,
    *,
    document_id: str = DOC_A,
    verdict: str = "pending",
    question: str = "Какой срок хранения документов установлен регламентом?",
    span: str = "документы хранятся в архиве не менее трёх лет",
    question_type: str = "text",
) -> Label:
    return Label(
        question_id=question_id,
        document_id=document_id,
        parent_ids=("h_2",),
        question=question,
        answer_span=span,
        question_type=question_type,
        source_sha256=SHA_A if document_id == DOC_A else SHA_B,
        labeler_model="deepseek-v4.1-flash",
        judge_model=MODEL,
        judge_verdict=verdict,
        prompt_hash="c" * 64,
        created_at="2026-11-02T16:10:49.040Z",
    )


def _accept(question_id: str, **kwargs) -> JudgeDecision:
    return JudgeDecision(
        question_id=question_id,
        verdict="accept",
        reason_code=None,
        reason="",
        judge_model=MODEL,
        judged_at=AT,
    )


def _reject(question_id: str, code: str = "not_answering", reason: str = "span не отвечает") -> JudgeDecision:
    return JudgeDecision(
        question_id=question_id,
        verdict="reject",
        reason_code=code,
        reason=reason,
        judge_model=MODEL,
        judged_at=AT,
    )


def test_accept_row_has_no_reason_code() -> None:
    row = decision_to_row(_accept("q-1"))

    assert tuple(row) == REPORT_FIELDS
    assert row["verdict"] == "accept"
    assert row["reason_code"] is None
    assert row["reason"] == ""


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verdict", "maybe"),
        ("reason_code", "looks_good"),
        ("reason", ""),
        ("reason", "две\nстроки"),
        ("reason", "x" * (REASON_MAX_CHARS + 1)),
        ("question_id", ""),
        ("judge_model", " "),
        ("judged_at", ""),
    ],
)
def test_reject_requires_valid_reason(field: str, value: object) -> None:
    data = {
        "question_id": "q-1",
        "verdict": "reject",
        "reason_code": "not_answering",
        "reason": "span не отвечает на вопрос",
        "judge_model": MODEL,
        "judged_at": AT,
    }
    data[field] = value

    with pytest.raises(EvalDataError):
        JudgeDecision(**data)


def test_accept_must_not_carry_reason() -> None:
    with pytest.raises(EvalDataError):
        JudgeDecision(
            question_id="q-1",
            verdict="accept",
            reason_code="not_answering",
            reason="",
            judge_model=MODEL,
            judged_at=AT,
        )
    with pytest.raises(EvalDataError):
        JudgeDecision(
            question_id="q-1",
            verdict="accept",
            reason_code=None,
            reason="ok",
            judge_model=MODEL,
            judged_at=AT,
        )


def test_all_task_reason_codes_are_accepted() -> None:
    assert set(JUDGE_REASONS) == {
        "span_missing",
        "span_not_in_parent",
        "not_answering",
        "answerable_without_context",
        "trivial",
        "wrong_type",
        "ambiguous",
        "duplicate",
        "format",
    }
    for code in JUDGE_REASONS:
        assert _reject("q-1", code=code).reason_code == code


def test_reason_must_be_a_string() -> None:
    with pytest.raises(EvalDataError, match="reason must be a string"):
        JudgeDecision(
            question_id="q-1",
            verdict="reject",
            reason_code="format",
            reason=42,  # type: ignore[arg-type]
            judge_model=MODEL,
            judged_at=AT,
        )


def test_decision_to_row_rejects_foreign_object() -> None:
    with pytest.raises(TypeError):
        decision_to_row({"question_id": "q-1"})  # type: ignore[arg-type]


def test_judged_labels_rejects_foreign_item_type() -> None:
    with pytest.raises(TypeError, match="Label or mapping"):
        judged_labels(("q-1",), [_accept("q-1")])  # type: ignore[arg-type]


def test_decision_row_roundtrip() -> None:
    decision = _reject("q-1", code="wrong_type", reason="вторая секция не нужна")
    row = decision_to_row(decision)

    assert decision_from_row(row) == decision
    assert decision_from_row(row).to_row() == row


def test_decision_from_row_reports_missing_fields_and_type() -> None:
    with pytest.raises(TypeError):
        decision_from_row(["not", "a", "mapping"])  # type: ignore[arg-type]

    with pytest.raises(EvalDataError) as excinfo:
        decision_from_row({"question_id": "q-1"}, index=3)

    message = str(excinfo.value)
    assert "row 4" in message
    assert "verdict" in message


def test_judged_labels_replaces_verdict_without_mutating_input() -> None:
    labels = (_label("q-1"), _label("q-2"))

    judged = judged_labels(labels, [_accept("q-1"), _reject("q-2")])

    assert [label.judge_verdict for label in judged] == ["accept", "reject"]
    # Вход не мутирован: исходные объекты остаются pending.
    assert [label.judge_verdict for label in labels] == ["pending", "pending"]
    # Новые объекты, а не те же самые.
    assert judged[0] is not labels[0]
    # Схема эталона не изменилась: ровно 12 полей REQ-4.
    assert tuple(judged[0].__dataclass_fields__) == LABELS_REQUIRED_FIELDS
    assert schema_problem(label_to_row(judged[0])) is None


def test_judged_labels_accepts_raw_mappings() -> None:
    rows = [
        {
            "question_id": "q-1",
            "document_id": DOC_A,
            "parent_ids": ["h_2"],
            "question": "Какой срок хранения документов установлен регламентом?",
            "answer_span": "документы хранятся в архиве не менее трёх лет",
            "question_type": "text",
            "source_sha256": SHA_A,
            "labeler_model": "deepseek-v4.1-flash",
            "judge_model": MODEL,
            "judge_verdict": "pending",
            "prompt_hash": "c" * 64,
            "created_at": "2026-11-02T16:10:49.040Z",
        }
    ]

    judged = judged_labels(rows, [_accept("q-1")])

    assert len(judged) == 1
    assert judged[0].judge_verdict == "accept"
    assert rows[0]["judge_verdict"] == "pending"


def test_judged_labels_requires_exact_decision_coverage() -> None:
    labels = (_label("q-1"), _label("q-2"))

    with pytest.raises(EvalDataError, match="missing judge decision"):
        judged_labels(labels, [_accept("q-1")])

    with pytest.raises(EvalDataError, match="without label"):
        judged_labels(labels, [_accept("q-1"), _accept("q-2"), _accept("q-3")])

    with pytest.raises(EvalDataError, match="duplicate judge decision"):
        judged_labels(labels, [_accept("q-1"), _accept("q-1")])

    with pytest.raises(EvalDataError, match="duplicate question_id"):
        judged_labels(
            (_label("q-1"), _label("q-1")), [_accept("q-1"), _accept("q-2")]
        )

    with pytest.raises(TypeError):
        judged_labels((_label("q-1"),), ["accept"])  # type: ignore[list-item]


def test_judged_labels_sorts_stably() -> None:
    labels = (
        _label("q-4", document_id=DOC_B),
        _label("q-3", document_id=DOC_B),
        _label("q-2", document_id=DOC_A),
        _label("q-1", document_id=DOC_A),
    )
    decisions = [_accept(label.question_id) for label in labels]

    judged = judged_labels(labels, decisions)

    assert [(label.document_id, label.question_id) for label in judged] == [
        (DOC_A, "q-1"),
        (DOC_A, "q-2"),
        (DOC_B, "q-3"),
        (DOC_B, "q-4"),
    ]


def test_accepted_labels_filters_and_sorts() -> None:
    judged = (
        _label("q-2", document_id=DOC_B, verdict="reject"),
        _label("q-2", document_id=DOC_A, verdict="accept"),
        _label("q-1", document_id=DOC_A, verdict="accept"),
        _label("q-1", document_id=DOC_B, verdict="accept"),
    )

    accepted = accepted_labels(judged)

    assert [(label.document_id, label.question_id) for label in accepted] == [
        (DOC_A, "q-1"),
        (DOC_A, "q-2"),
        (DOC_B, "q-1"),
    ]
    with pytest.raises(TypeError):
        accepted_labels(["q-1"])  # type: ignore[list-item]


def test_write_judged_writes_consistent_artifacts(tmp_path: Path) -> None:
    labels = (
        _label("q-1"),
        _label("q-2", verdict="reject"),
        _label("q-3", document_id=DOC_B),
    )
    decisions = [_accept("q-1"), _reject("q-2", code="span_missing"), _accept("q-3")]

    outputs = write_judged(tmp_path, judged_labels(labels, decisions), decisions)

    assert outputs.judged == 3
    assert outputs.accepted == 2
    assert outputs.judged_dir == tmp_path / JUDGED_DIR
    assert outputs.report_path == tmp_path / JUDGE_REPORT_FILE

    # Отклонённые строки не теряются: по документу записаны все вопросы.
    judged_doc_a = read_jsonl(outputs.judged_dir / f"{DOC_A}.jsonl")
    judged_doc_b = read_jsonl(outputs.judged_dir / f"{DOC_B}.jsonl")
    assert [row["question_id"] for row in judged_doc_a] == ["q-1", "q-2"]
    assert [row["judge_verdict"] for row in judged_doc_a] == ["accept", "reject"]
    assert [row["question_id"] for row in judged_doc_b] == ["q-3"]
    # Те же 12 полей, что во входе.
    for row in judged_doc_a + judged_doc_b:
        assert tuple(row) == LABELS_REQUIRED_FIELDS

    report = read_jsonl(outputs.report_path)
    assert [row["question_id"] for row in report] == ["q-1", "q-2", "q-3"]
    for row in report:
        assert tuple(row) == REPORT_FIELDS
    assert report[1]["reason_code"] == "span_missing"
    assert report[1]["reason"] == "span не отвечает"

    # labels.jsonl — только accept, порядок (document_id, question_id).
    accepted = load_labels(outputs.labels_path)
    assert [(label.document_id, label.question_id) for label in accepted] == [
        (DOC_A, "q-1"),
        (DOC_B, "q-3"),
    ]
    assert all(label.judge_verdict == "accept" for label in accepted)


def test_write_judged_is_byte_identical_on_rerun(tmp_path: Path) -> None:
    labels = (_label("q-1"), _label("q-2"))
    decisions = [_accept("q-1"), _reject("q-2", code="format")]
    judged = judged_labels(labels, decisions)

    first = write_judged(tmp_path, judged, decisions)
    snapshot = {
        path.name: path.read_bytes()
        for path in (
            first.judged_dir / f"{DOC_A}.jsonl",
            first.report_path,
            first.labels_path,
        )
    }
    second = write_judged(tmp_path, judged, decisions)

    assert snapshot[first.report_path.name] == second.report_path.read_bytes()
    assert snapshot[first.labels_path.name] == second.labels_path.read_bytes()
    assert (
        snapshot[f"{DOC_A}.jsonl"]
        == (second.judged_dir / f"{DOC_A}.jsonl").read_bytes()
    )


def test_write_judged_requires_decisions_for_all_rows(tmp_path: Path) -> None:
    labels = judged_labels((_label("q-1"),), [_accept("q-1")])

    with pytest.raises(EvalDataError, match="missing judge decision"):
        write_judged(tmp_path, labels, [_accept("q-2")])
    with pytest.raises(TypeError):
        write_judged(tmp_path, [{"question_id": "q-1"}], [_accept("q-1")])  # type: ignore[list-item]


def test_report_does_not_leak_reason_beyond_limit(tmp_path: Path) -> None:
    decision = _reject("q-1", code="ambiguous", reason="я" * REASON_MAX_CHARS)
    outputs = write_judged(
        tmp_path,
        judged_labels((_label("q-1"),), [decision]),
        [decision],
    )

    raw = outputs.report_path.read_text(encoding="utf-8")
    row = json.loads(raw.splitlines()[0])
    assert len(row["reason"]) == REASON_MAX_CHARS
    assert "\n" not in raw.strip()
