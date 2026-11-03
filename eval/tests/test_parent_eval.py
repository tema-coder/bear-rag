"""E3-T4: ParentIndex, parent-метрики, журнал ошибок и отчёт (offline).

AC-5 проверяется на ``ParentIndex`` из артефактов E2: секция из 4 чанков,
ответ в чанке 2 → ``AnswerContainment@10 = 1``; удаление чанка 2 из индекса →
``0``. Отдельно проверяются fallback ``parent_id=None`` по ``sequence``,
средняя доля ``multi_section``, дописывание ``failures.jsonl`` без потери
исторических строк E2 и совпадение чисел отчёта с ``run.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.cli import main
from eval.datasets.labels import Label
from eval.harness.failures import (
    append_failures,
    count_by_stage,
    failure_row,
)
from eval.harness.parents import ParentIndex, evaluate_parents
from eval.io.jsonl import read_json, read_jsonl
from eval.metrics import CorpusChunk
from eval.report.markdown import REQUIRED_SECTIONS, render_report

DOC = "docA"
MISSING = "docMissing"
SPAN = "сорок два процента"
TEXTS = (
    "Первое предложение раздела",
    "Второе предложение раздела",
    "Ответ сорок два процента",
    "Четвёртое предложение раздела",
)


def _chunk(
    chunk_id: str,
    text: str,
    *,
    document_id: str = DOC,
    parent_id: str | None = "h_1",
    chunk_order: int = 0,
    sequence: int = 0,
) -> CorpusChunk:
    return CorpusChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        text=text,
        parent_id=parent_id,
        chunk_order=chunk_order,
        sequence=sequence,
    )


def _section_chunks() -> tuple[CorpusChunk, ...]:
    return tuple(
        _chunk(f"s{index}", text, chunk_order=index, sequence=index)
        for index, text in enumerate(TEXTS)
    )


def _label(
    question_id: str,
    *,
    document_id: str = DOC,
    parent_ids: tuple[str | None, ...] = ("h_1",),
    answer_span: str = SPAN,
    question_type: str = "text",
) -> Label:
    return Label(
        question_id=question_id,
        document_id=document_id,
        parent_ids=parent_ids,
        question="Какой процент указан в разделе?",
        answer_span=answer_span,
        question_type=question_type,
        source_sha256="a" * 64,
        labeler_model="stub-labeler",
        judge_model="stub-judge",
        judge_verdict="accept",
        prompt_hash="b" * 64,
        created_at="2026-11-03T00:00:00+00:00",
    )


def _record(
    question_id: str,
    *,
    chunk_id: str | None,
    document_id: str = DOC,
    parent_id: str | None = "h_1",
    mode: str = "hybrid",
) -> dict[str, object]:
    hits: list[dict[str, object]] = []
    if chunk_id is not None:
        hits.append(
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "parent_id": parent_id,
                "rank": 1,
            }
        )
    return {"question_id": question_id, "mode": mode, "hits": hits}


def _write_chunks_artifact(
    chunks_dir: Path,
    document_id: str,
    chunks: tuple[CorpusChunk, ...],
    *,
    chunker: str = "recursive",
) -> None:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "document_id": document_id,
        "chunker": chunker,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "parent_id": chunk.parent_id,
                "chunk_order": chunk.chunk_order,
                "sequence": chunk.sequence,
                "text": chunk.text,
            }
            for chunk in chunks
        ],
    }
    (chunks_dir / f"{document_id}.{chunker}.json").write_text(
        json.dumps(artifact, ensure_ascii=False),
        encoding="utf-8",
    )


# --- AC-5: сборка родителя и падение containment --------------------------


def test_ac5_parent_index_assembles_all_chunks_in_order() -> None:
    index = ParentIndex.from_chunks(_section_chunks())
    assert index.parent_text(DOC, "h_1") == "\n".join(TEXTS)
    assert index.parents_of(DOC) == frozenset({"h_1"})
    assert index.chunk_to_parent["s2"].parent_id == "h_1"
    assert index.assembly_summary() == {
        "mode": "chunk_order",
        "parents_total": 1,
        "chunks_total": 4,
    }


def test_ac5_containment_is_one_then_zero_after_removing_chunk() -> None:
    index = ParentIndex.from_chunks(_section_chunks())
    labels = (_label("q_ac5"),)
    records = (_record("q_ac5", chunk_id="s2"),)

    metrics = evaluate_parents(records, index, labels)
    assert metrics.parent_recall_at[10] == 1.0
    assert metrics.answer_containment_at[10] == 1.0
    assert metrics.header_parent_share == 1.0
    assert metrics.parent_id_coverage == 1.0

    broken = ParentIndex.from_chunks(
        tuple(chunk for chunk in _section_chunks() if chunk.chunk_id != "s2")
    )
    broken_metrics = evaluate_parents(records, broken, labels)
    # Родитель по-прежнему извлечён (хит s2 в выдаче), но текста ответа в
    # собранном родителе нет — это пересечение, а не условная вероятность.
    assert broken_metrics.parent_recall_at[10] == 1.0
    assert broken_metrics.answer_containment_at[10] == 0.0


def test_parent_index_reads_e2_artifacts_without_rechunking(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "chunks"
    _write_chunks_artifact(chunks_dir, DOC, _section_chunks())
    index = ParentIndex.from_chunks_dir(chunks_dir, "recursive")
    assert index.chunks_total == 4
    assert index.parent_text(DOC, "h_1") == "\n".join(TEXTS)


# --- parent_id=None: fallback на sequence ---------------------------------


def test_document_unit_uses_sequence_fallback() -> None:
    chunks = (
        _chunk("late", "третья часть", parent_id=None, chunk_order=0, sequence=30),
        _chunk("early", "первая часть", parent_id=None, chunk_order=0, sequence=10),
        _chunk("mid", "вторая часть", parent_id=None, chunk_order=0, sequence=20),
    )
    index = ParentIndex.from_chunks(chunks)
    assert index.parent_text(DOC, None) == "первая часть\nвторая часть\nтретья часть"
    assert index.parents_of(DOC) == frozenset({None})
    assert index.assembly_summary()["mode"] == "sequence_fallback"

    labels = (_label("q_doc", parent_ids=(None,), answer_span="вторая часть"),)
    metrics = evaluate_parents(
        (_record("q_doc", chunk_id="mid", parent_id=None),), index, labels
    )
    assert metrics.answer_containment_at[10] == 1.0


# --- multi_section: средняя доля покрытых родителей -----------------------


def test_multi_section_recall_is_average_covered_share() -> None:
    chunks = _section_chunks() + (
        _chunk("o0", "Другой раздел без ответа", parent_id="h_2", sequence=4),
    )
    index = ParentIndex.from_chunks(chunks)
    labels = (
        _label("q_multi", parent_ids=("h_1", "h_2"), question_type="multi_section"),
    )

    half = evaluate_parents((_record("q_multi", chunk_id="s0"),), index, labels)
    assert half.parent_recall_at[10] == pytest.approx(0.5)
    assert half.answer_containment_at[10] == 1.0

    wrong_parent = evaluate_parents(
        (_record("q_multi", chunk_id="o0", parent_id="h_2"),), index, labels
    )
    assert wrong_parent.parent_recall_at[10] == pytest.approx(0.5)
    assert wrong_parent.answer_containment_at[10] == 0.0


# --- failures.jsonl: дописывание без потери строк E2 ----------------------


def test_append_failures_preserves_e2_rows_and_order(tmp_path: Path) -> None:
    path = tmp_path / "failures.jsonl"
    legacy = {
        "document_id": "d1",
        "path": "ресурс бфо.docx",
        "format": "docx",
        "status": "failed",
        "error_type": "document_parse_error",
        "message": "boom",
    }
    index_row = {
        "stage": "index",
        "document_id": "d1",
        "error_type": "document_parse_error",
        "message": "boom",
    }
    path.write_text(
        json.dumps(legacy, ensure_ascii=False) + "\n"
        + json.dumps(index_row, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    total = append_failures(
        path,
        [
            failure_row(
                "report",
                document_id="d2",
                error_type="missing_document",
                message="absent",
                run_id="run-1",
            )
        ],
    )
    rows = read_jsonl(path)
    assert total == 3
    assert rows[0] == legacy
    assert rows[1] == index_row
    assert rows[2] == {
        "stage": "report",
        "document_id": "d2",
        "error_type": "missing_document",
        "message": "absent",
        "run_id": "run-1",
    }
    assert count_by_stage(rows) == {
        "extract": 1,
        "chunk": 0,
        "index": 1,
        "query": 0,
        "report": 1,
    }


# --- Отчёт: секции и совпадение чисел с run.json --------------------------


def _run_fixture() -> dict[str, object]:
    hybrid = {
        "overall": {
            "parent_recall@1": 0.4,
            "parent_recall@5": 0.6,
            "parent_recall@10": 0.7,
            "answer_containment@1": 0.3,
            "answer_containment@5": 0.5,
            "answer_containment@10": 0.6,
            "questions": 10,
            "header_parent_share": 0.825,
            "parent_id_coverage": 1.0,
        },
        "by_question_type": {
            "text": {
                "parent_recall@1": 0.5,
                "parent_recall@5": 0.7,
                "parent_recall@10": 0.8,
                "answer_containment@1": 0.4,
                "answer_containment@5": 0.6,
                "answer_containment@10": 0.7,
                "questions": 6,
            }
        },
    }
    dense = {
        "overall": {
            "parent_recall@1": 0.2,
            "parent_recall@5": 0.5,
            "parent_recall@10": 0.9,
            "answer_containment@1": 0.1,
            "answer_containment@5": 0.4,
            "answer_containment@10": 0.8,
            "questions": 10,
            "header_parent_share": 0.825,
            "parent_id_coverage": 1.0,
        },
        "by_question_type": {
            "table": {
                "parent_recall@1": 0.0,
                "parent_recall@5": 0.5,
                "parent_recall@10": 1.0,
                "answer_containment@1": 0.0,
                "answer_containment@5": 0.5,
                "answer_containment@10": 1.0,
                "questions": 4,
            }
        },
    }
    return {
        "run_id": "run-1",
        "modes": ["hybrid", "dense_only"],
        "config_hash": "a" * 64,
        "collection_name": "rag_eval_" + "a" * 64,
        "hnsw_ef": None,
        "effective_ef": 100,
        "embedding_device": "cuda",
        "embedding_dtype": "float16",
        "sparse_device": "cpu",
        "sparse_dtype": "float32",
        "cold": True,
        "warm_duration_s": None,
        "peak_rss_mb": 123.456,
        "versions": {"python": "3.12.14", "torch": "2.14.1"},
        "documents": 1,
        "chunks_total": 4,
        "questions": 10,
        "metrics": {"parent": {"hybrid": hybrid, "dense_only": dense}},
        "parent_assembly": {
            "mode": "chunk_order",
            "parents_total": 1,
            "chunks_total": 4,
        },
        "parent_diagnostics": {
            "header_parent_share": 0.825,
            "parent_id_coverage": 1.0,
        },
        "failed_by_stage": {
            "extract": 1,
            "chunk": 0,
            "index": 1,
            "query": 0,
            "report": 0,
        },
    }


def test_report_has_all_sections_and_numbers_match_run_json() -> None:
    run = _run_fixture()
    report = render_report(run, title="Eval run run-1")

    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in report
    assert "### Окружение/конфиг" in report
    assert f"| config_hash | {run['config_hash']} |" in report
    assert "| hnsw_ef | null |" in report
    assert "| embedding_device | cuda |" in report
    assert "| cold | да |" in report
    assert f"{run['peak_rss_mb']:.2f}" in report

    # Числа слоя 3 берутся из run.json без пересчёта.
    for mode in ("hybrid", "dense_only"):
        overall = run["metrics"]["parent"][mode]["overall"]
        for key, value in overall.items():
            if isinstance(value, float):
                assert f"{value:.6f}" in report
    by_type = run["metrics"]["parent"]["hybrid"]["by_question_type"]["text"]
    assert f"{by_type['parent_recall@10']:.6f}" in report
    assert "| text |" in report
    assert "| table |" in report

    # Ошибки по стадиям и ссылка на журнал.
    assert "| extract | 1 |" in report
    assert "| index | 1 |" in report
    assert "[failures.jsonl](failures.jsonl)" in report


# --- CLI: parent-eval дополняет run.json, report рендерит отчёт -----------


def _prepare_cli_run(tmp_path: Path) -> tuple[Path, Path, Path]:
    results = tmp_path / "results"
    datasets = tmp_path / "datasets"
    run_dir = results / "run-1"
    run_dir.mkdir(parents=True)
    (results / "idx").mkdir(parents=True)
    (results / "idx" / "run.json").write_text(
        json.dumps(
            {
                "run_id": "idx",
                "embedding_device": "cuda",
                "embedding_dtype": "float16",
                "sparse_device": "cpu",
                "sparse_dtype": "float32",
                "cold": True,
                "warm_duration_s": None,
            }
        ),
        encoding="utf-8",
    )
    run = {
        "run_id": "run-1",
        "chunker": "recursive",
        "modes": ["hybrid", "dense_only"],
        "index_run_id": "idx",
        "config_hash": "a" * 64,
        "collection_name": "rag_eval_" + "a" * 64,
        "hnsw_ef": None,
        "effective_ef": 100,
        "versions": {"python": "3.12.14"},
        "peak_rss_mb": 10.0,
        "metrics": {"retrieval": {"hybrid": {"overall": {}}}},
    }
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    rows = [
        _record("q1", chunk_id="s0", mode="hybrid"),
        _record("q1", chunk_id="s0", mode="dense_only"),
        _record("q2", chunk_id=None, document_id=MISSING, mode="hybrid"),
        _record("q2", chunk_id=None, document_id=MISSING, mode="dense_only"),
    ]
    (run_dir / "per_query.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    _write_chunks_artifact(datasets / "chunks", DOC, _section_chunks())
    labels = [_label("q1"), _label("q2", document_id=MISSING)]
    (datasets / "labels.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "question_id": label.question_id,
                    "document_id": label.document_id,
                    "parent_ids": list(label.parent_ids),
                    "question": label.question,
                    "answer_span": label.answer_span,
                    "question_type": label.question_type,
                    "source_sha256": label.source_sha256,
                    "labeler_model": label.labeler_model,
                    "judge_model": label.judge_model,
                    "judge_verdict": label.judge_verdict,
                    "prompt_hash": label.prompt_hash,
                    "created_at": label.created_at,
                },
                ensure_ascii=False,
            )
            + "\n"
            for label in labels
        ),
        encoding="utf-8",
    )
    legacy = {
        "document_id": "d1",
        "path": "ресурс бфо.docx",
        "format": "docx",
        "status": "failed",
        "error_type": "document_parse_error",
        "message": "boom",
    }
    (datasets / "failures.jsonl").write_text(
        json.dumps(legacy, ensure_ascii=False) + "\n"
        + json.dumps(
            {
                "stage": "index",
                "document_id": "d1",
                "error_type": "document_parse_error",
                "message": "boom",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return results, datasets, run_dir


def test_cli_parent_eval_marks_missing_document_and_report_renders(
    tmp_path: Path,
) -> None:
    results, datasets, run_dir = _prepare_cli_run(tmp_path)
    before = (run_dir / "per_query.jsonl").read_bytes()

    code = main(
        [
            "parent-eval",
            "--run-id",
            "run-1",
            "--results",
            str(results),
            "--datasets",
            str(datasets),
        ]
    )
    assert code == 0
    # per_query.jsonl не перезаписывается.
    assert (run_dir / "per_query.jsonl").read_bytes() == before

    run = read_json(run_dir / "run.json")
    hybrid = run["metrics"]["parent"]["hybrid"]["overall"]
    assert hybrid["parent_recall@10"] == pytest.approx(0.5)
    assert hybrid["answer_containment@10"] == pytest.approx(0.5)
    assert run["parent_assembly"] == {
        "mode": "chunk_order",
        "parents_total": 1,
        "chunks_total": 4,
    }
    assert run["failed_by_stage"]["report"] == 1
    assert run["failed_by_stage"]["extract"] == 1
    assert run["failed_by_stage"]["index"] == 1
    assert run["embedding_device"] == "cuda"
    assert run["cold"] is True

    journal = read_jsonl(datasets / "failures.jsonl")
    assert len(journal) == 3
    assert journal[0]["error_type"] == "document_parse_error"
    assert journal[1]["stage"] == "index"
    assert journal[2]["stage"] == "report"
    assert journal[2]["document_id"] == MISSING
    assert journal[2]["run_id"] == "run-1"

    code = main(
        ["report", "--run-id", "run-1", "--results", str(results)]
    )
    assert code == 0
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Слой 3 — достаточность контекста" in report
    assert "### Окружение/конфиг" in report
    assert "| report | 1 |" in report
    assert f"{hybrid['parent_recall@10']:.6f}" in report
    assert "[failures.jsonl](failures.jsonl)" in report
