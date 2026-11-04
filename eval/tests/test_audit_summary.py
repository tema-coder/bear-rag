"""E5-T4: версионирование аудита и ``audit_agreement`` (REQ-26).

Тесты offline: только синтетические :class:`Label`, временные JSONL и
``render_report``. Qdrant, веса и сеть не используются. Проверяется:

* agreement 1.0 / 0.8 и порог ``reliable >= 0.9``;
* неполная выборка, дубли и лишние строки → :class:`EvalDataError`;
* поля версионирования (``audit_version``/``sample_seed``/``source_sha256``)
  дописываются без изменения вердиктов и без мутации входа;
* секция «Аудит эталонов» и предупреждение ``labels_unreliable`` в отчёте;
* CLI ``audit-report`` пишет ``labels.audit.*`` в ``run.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.cli import main as cli_main
from eval.datasets.audit import (
    AUDIT_SAMPLE_SEED,
    AUDIT_VERSION,
    audit_source_sha256,
    audit_summary,
    sample_audit,
    version_audit_rows,
    write_audit_template,
)
from eval.datasets.labels import Label, write_labels
from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl
from eval.report.markdown import render_report

SOURCE_SHA = "a" * 64


def _label(index: int, *, verdict: str = "accept") -> Label:
    """Синтетический принятый эталон; ``question_id`` уникален."""
    return Label(
        question_id=f"q_{index:04d}",
        document_id=f"doc-{index % 5}",
        parent_ids=("h_1",),
        question=f"Вопрос номер {index}?",
        answer_span=f"Ответ номер {index}.",
        question_type="text",
        source_sha256="b" * 64,
        labeler_model="coder:test",
        judge_model="coder:test",
        judge_verdict=verdict,
        prompt_hash="c" * 64,
        created_at="2026-11-02T00:00:00.000Z",
    )


def _labels(count: int = 100) -> tuple[Label, ...]:
    return tuple(_label(index) for index in range(count))


def _audit_rows(
    labels: tuple[Label, ...], verdicts: tuple[str, ...]
) -> tuple[dict[str, object], ...]:
    """Строки аудита по детерминированной выборке (10% от 100)."""
    sample = sample_audit(labels, fraction=0.10, seed=AUDIT_SAMPLE_SEED)
    assert len(verdicts) == len(sample)
    return tuple(
        {
            "question_id": label.question_id,
            "auditor": "tester",
            "verdict": verdict,
            "comment": "проверено",
            "audited_at": "2026-11-02T23:10:00.000Z",
            "audit_version": AUDIT_VERSION,
            "sample_seed": AUDIT_SAMPLE_SEED,
            "source_sha256": SOURCE_SHA,
        }
        for label, verdict in zip(sample, verdicts)
    )


# ---------------------------------------------------------------------------
# agreement / reliable
# ---------------------------------------------------------------------------


def test_audit_summary_all_agree() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 10)

    summary = audit_summary(labels, rows)

    assert summary == {
        "sampled": 10,
        "agreed": 10,
        "disagreed": 0,
        "agreement": 1.0,
        "sample_seed": 42,
        "reliable": True,
    }


def test_audit_summary_below_threshold_is_unreliable() -> None:
    labels = _labels()
    rows = _audit_rows(
        labels, ("agree",) * 8 + ("disagree", "fix")
    )

    summary = audit_summary(labels, rows)

    assert summary["sampled"] == 10
    assert summary["agreed"] == 8
    assert summary["disagreed"] == 2
    assert summary["agreement"] == pytest.approx(0.8)
    assert summary["reliable"] is False


def test_audit_summary_threshold_is_inclusive() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 9 + ("disagree",))

    summary = audit_summary(labels, rows)

    assert summary["agreement"] == pytest.approx(0.9)
    assert summary["reliable"] is True


def test_audit_summary_only_counts_accepted_labels() -> None:
    accepted = _labels(100)
    rejected = tuple(_label(index, verdict="reject") for index in range(100, 200))
    rows = _audit_rows(accepted, ("agree",) * 10)

    summary = audit_summary((*accepted, *rejected), rows)

    assert summary["sampled"] == 10
    assert summary["agreement"] == 1.0


# ---------------------------------------------------------------------------
# полнота выборки
# ---------------------------------------------------------------------------


def test_incomplete_sample_raises_with_question_id() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 10)
    dropped = rows[-1]["question_id"]

    with pytest.raises(EvalDataError) as error:
        audit_summary(labels, rows[:-1])

    assert str(dropped) in str(error.value)


def test_duplicate_audit_rows_raise() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 10)

    with pytest.raises(EvalDataError, match="duplicates"):
        audit_summary(labels, (*rows, rows[0]))


def test_extra_audit_rows_raise() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 10)
    extra = {**rows[0], "question_id": "q_outside"}

    with pytest.raises(EvalDataError, match="outside the 10% sample"):
        audit_summary(labels, (*rows, extra))


def test_unfilled_verdict_raises() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 10)
    empty = {**rows[0], "verdict": ""}

    with pytest.raises(EvalDataError, match="no verdict"):
        audit_summary(labels, (empty, *rows[1:]))


def test_incompatible_sample_seed_raises() -> None:
    labels = _labels()
    rows = _audit_rows(labels, ("agree",) * 10)
    stale = {**rows[0], "sample_seed": 7}

    with pytest.raises(EvalDataError, match="sample_seed"):
        audit_summary(labels, (stale, *rows[1:]))


# ---------------------------------------------------------------------------
# версионирование
# ---------------------------------------------------------------------------


def test_version_audit_rows_adds_metadata_and_keeps_verdicts() -> None:
    source = (
        {
            "question_id": "q_1",
            "auditor": "tester",
            "verdict": "agree",
            "comment": "проверено",
            "audited_at": "2026-11-02T00:00:00.000Z",
        },
    )

    versioned = version_audit_rows(source, source_sha256=SOURCE_SHA)

    assert versioned[0]["verdict"] == "agree"
    assert versioned[0]["audit_version"] == AUDIT_VERSION
    assert versioned[0]["sample_seed"] == AUDIT_SAMPLE_SEED
    assert versioned[0]["source_sha256"] == SOURCE_SHA
    # Вход не мутируется (AGENTS.md п.7).
    assert "audit_version" not in source[0]
    assert "source_sha256" not in source[0]


def test_write_audit_template_versions_and_preserves_existing_verdicts(
    tmp_path: Path,
) -> None:
    labels = _labels()
    sample = sample_audit(labels, fraction=0.10, seed=AUDIT_SAMPLE_SEED)
    path = tmp_path / "labels_audit.jsonl"

    written = write_audit_template(
        path, sample, seed=AUDIT_SAMPLE_SEED, source_sha256=SOURCE_SHA
    )
    assert written == 10
    rows = read_jsonl(path)
    assert all(
        row["audit_version"] == AUDIT_VERSION
        and row["sample_seed"] == AUDIT_SAMPLE_SEED
        and row["source_sha256"] == SOURCE_SHA
        for row in rows
    )

    audited = {**rows[0], "verdict": "agree", "comment": "проверено"}
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in (audited, *rows[1:]))
        + "\n",
        encoding="utf-8",
    )
    write_audit_template(
        path, sample, seed=AUDIT_SAMPLE_SEED, source_sha256=SOURCE_SHA
    )

    preserved = {row["question_id"]: row for row in read_jsonl(path)}
    assert preserved[audited["question_id"]]["verdict"] == "agree"
    assert preserved[audited["question_id"]]["comment"] == "проверено"
    assert all(row["audit_version"] == AUDIT_VERSION for row in preserved.values())


def test_audit_source_sha256_matches_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_bytes(b"labels\n")

    digest = audit_source_sha256(path)

    assert len(digest) == 64
    assert digest == __import__("hashlib").sha256(b"labels\n").hexdigest()


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------


def _run(agreement: float, *, reliable: bool) -> dict[str, object]:
    return {
        "run_id": "run-1",
        "labels": {
            "audit": {
                "sampled": 10,
                "agreed": 10 if reliable else 8,
                "disagreed": 0 if reliable else 2,
                "agreement": agreement,
                "sample_seed": 42,
                "reliable": reliable,
                "audit_version": AUDIT_VERSION,
                "source_sha256": SOURCE_SHA,
                "labels_unreliable": not reliable,
            }
        },
    }


def _section(report: str, name: str) -> str:
    start = report.index(f"## {name}")
    rest = report[start + len(f"## {name}"):]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


def test_report_contains_audit_agreement_section() -> None:
    report = render_report(_run(1.0, reliable=True), title="Eval run run-1")

    section = _section(report, "Аудит эталонов")
    assert "| audit_agreement | 1.000000 |" in section
    assert "| sample_seed | 42 |" in section
    assert "| source_sha256 | " + SOURCE_SHA + " |" in section
    assert "| reliable | да |" in section


def test_report_warns_when_labels_unreliable() -> None:
    report = render_report(_run(0.8, reliable=False), title="Eval run run-1")

    audit_section = _section(report, "Аудит эталонов")
    assert "| audit_agreement | 0.800000 |" in audit_section
    assert "labels_unreliable" in audit_section

    threats = _section(report, "Угрозы валидности")
    assert "labels_unreliable (REQ-26)" in threats


def test_audit_report_cli_writes_run_json(tmp_path: Path) -> None:
    labels = _labels()
    labels_path = tmp_path / "labels.jsonl"
    write_labels(labels_path, labels)
    sample = sample_audit(labels, fraction=0.10, seed=AUDIT_SAMPLE_SEED)
    rows = tuple(
        {
            "question_id": label.question_id,
            "auditor": "tester",
            "verdict": "agree",
            "comment": "проверено",
            "audited_at": "2026-11-02T23:10:00.000Z",
        }
        for label in sample
    )
    audit_path = tmp_path / "labels_audit.jsonl"
    audit_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    run_dir = results_dir / "run-1"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": "run-1", "chunker": "recursive"}),
        encoding="utf-8",
    )

    exit_code = cli_main(
        [
            "audit-report",
            "--labels",
            str(labels_path),
            "--audit",
            str(audit_path),
            "--run-id",
            "run-1",
            "--results",
            str(results_dir),
            "--datasets",
            str(tmp_path),
            "--write-audit",
        ]
    )

    assert exit_code == 0
    run = read_json(run_dir / "run.json")
    audit = run["labels"]["audit"]
    assert audit["sampled"] == 10
    assert audit["agreed"] == 10
    assert audit["agreement"] == 1.0
    assert audit["reliable"] is True
    assert audit["labels_unreliable"] is False
    assert run["labels_unreliable"] is False
    # --write-audit дописал версию, не тронув вердикты.
    assert all(row["verdict"] == "agree" for row in read_jsonl(audit_path))
    assert all(
        row["source_sha256"] == audit_source_sha256(labels_path)
        for row in read_jsonl(audit_path)
    )
    assert "## Аудит эталонов" in (run_dir / "report.md").read_text(
        encoding="utf-8"
    )
