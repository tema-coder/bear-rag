"""Тесты схемы, валидатора и аудита эталонов (REQ-4, REQ-5, REQ-26, RISK-10).

Все проверки — на синтетическом корпусе в ``tmp_path``: markdown-выгрузка,
``meta.json`` и артефакты ``chunks/`` пишутся вручную. Ни парсеров, ни сети,
ни Qdrant. Тесты фиксируют матрицу «нарушение → причина отказа», замены типов,
детерминизм выборки аудита и коды CLI.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import fields, replace
from pathlib import Path

import pytest

from eval.cli import main as cli_main
from eval.datasets.audit import (
    AUDIT_AGREEMENT_THRESHOLD,
    AUDIT_VERDICTS,
    audit_agreement,
    audit_template,
    audited_count,
    sample_audit,
    sample_size,
    write_audit_template,
)
from eval.datasets.labels import (
    LABELS_FILE,
    LABELS_REQUIRED_FIELDS,
    QUESTION_TYPES,
    REJECTED_FILE,
    Label,
    label_from_row,
    label_to_row,
    load_labels,
    schema_problem,
    write_labels,
)
from eval.datasets.validate import (
    JACCARD_THRESHOLD,
    PROFILE_SCHEMA_VERSION,
    TARGET_PER_DOCUMENT,
    TRIVIAL_SHARE_THRESHOLD,
    DocumentProfile,
    ValidationReport,
    load_profile,
    validate_labels,
    write_validation_outputs,
)
from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl

DOC_A = "doc-a"
DOC_B = "doc-b"
DOC_C = "doc-c"
#: sha256 исходного файла в ``meta.source_sha256`` (провенанс старого формата).
SOURCE_SHA_A = "a" * 64
SOURCE_SHA_B = "b" * 64

MARKDOWN_A = """# Регламент приёмки

Раздел первый описывает порядок приёмки поставки товаров на склад.

Таблица показателей: выручка за квартал составила сорок два миллиона рублей.

## Ответственность

Раздел второй фиксирует ответственность кладовщика за недостачу.

Срок хранения скоропортящихся продуктов не превышает семидесяти двух часов.
"""

MARKDOWN_B = """# Отпуска

Единый раздел содержит сведения о графике отпусков сотрудников отдела логистики.

Перенос отпуска согласуется с руководителем не позднее чем за две недели.

Компенсация за неиспользованные дни выплачивается при увольнении работника.
"""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: Провенанс эталона: sha256 выгруженного Markdown (``meta.markdown_sha256``).
SHA_A = _sha256(MARKDOWN_A)
SHA_B = _sha256(MARKDOWN_B)


def _chunk(
    number: int,
    *,
    text: str,
    parent_id: str,
    chunk_order: int,
    block_type: str = "text",
) -> dict:
    return {
        "chunk_id": f"chunk-{number}",
        "sequence": number,
        "text": text,
        "text_for_embedding": None,
        "token_count": len(text.split()),
        "parent_id": parent_id,
        "chunk_order": chunk_order,
        "block_type": block_type,
        "breadcrumb": None,
    }


def _chunks_a() -> list[dict]:
    return [
        _chunk(
            0,
            text="Раздел первый описывает порядок приёмки поставки товаров на склад.",
            parent_id="h_1",
            chunk_order=0,
        ),
        _chunk(
            1,
            text=(
                "Таблица показателей: выручка за квартал составила "
                "сорок два миллиона рублей."
            ),
            parent_id="h_1",
            chunk_order=1,
            block_type="table",
        ),
        _chunk(
            2,
            text="Раздел второй фиксирует ответственность кладовщика за недостачу.",
            parent_id="h_2",
            chunk_order=0,
        ),
        _chunk(
            3,
            text=(
                "Срок хранения скоропортящихся продуктов не превышает "
                "семидесяти двух часов."
            ),
            parent_id="h_2",
            chunk_order=1,
        ),
    ]


def _chunks_b() -> list[dict]:
    return [
        _chunk(
            0,
            text=(
                "Единый раздел содержит сведения о графике отпусков "
                "сотрудников отдела логистики."
            ),
            parent_id="doc_doc-b",
            chunk_order=0,
        ),
        _chunk(
            1,
            text=(
                "Перенос отпуска согласуется с руководителем не позднее чем "
                "за две недели."
            ),
            parent_id="doc_doc-b",
            chunk_order=1,
        ),
        _chunk(
            2,
            text=(
                "Компенсация за неиспользованные дни выплачивается при "
                "увольнении работника."
            ),
            parent_id="doc_doc-b",
            chunk_order=2,
        ),
    ]


#: B-E8: табличный документ без прозы — все чанки ``block_type == "table"``.
DOC_T = "doc-t"

TABLE_ROWS = (
    "Заявка сто один: ноутбук, три штуки, отдел снабжения.",
    "Заявка сто два: монитор диагональю двадцать семь дюймов "
    "для отдела аналитики.",
    "Заявка сто три: принтер лазерный, одна штука, для бухгалтерии.",
    "Заявка сто четыре: кресло офисное, шесть штук, для отдела кадров.",
    "Заявка сто пять: коммутатор сетевой, две штуки, для серверной комнаты.",
)

MARKDOWN_T = "# Реестр заявок\n\n" + "\n".join(TABLE_ROWS) + "\n"
SHA_T = _sha256(MARKDOWN_T)


def _chunks_table_only() -> list[dict]:
    """Пять табличных чанков с одним родителем — прозы в документе нет."""
    return [
        _chunk(
            number,
            text=text,
            parent_id="tbl_1",
            chunk_order=number,
            block_type="table",
        )
        for number, text in enumerate(TABLE_ROWS)
    ]


def _table_only_labels(count: int = 5) -> tuple[Label, ...]:
    """Вопросы типа ``table`` по значениям ячеек табличного документа."""
    questions = (
        (
            "Какую вычислительную технику запросил отдел снабжения "
            "по первой заявке?",
            "ноутбук, три штуки, отдел снабжения",
        ),
        (
            "Какое оборудование предназначено для сотрудников "
            "аналитического подразделения?",
            "монитор диагональю двадцать семь дюймов",
        ),
        (
            "Что требуется финансовой службе согласно третьей заявке?",
            "принтер лазерный, одна штука",
        ),
        (
            "Сколько посадочных мест нужно оборудовать для сотрудников "
            "управления персоналом?",
            "кресло офисное, шесть штук",
        ),
        (
            "Какое устройство нужно смонтировать в помещении "
            "с оборудованием?",
            "коммутатор сетевой, две штуки",
        ),
    )
    return tuple(
        _label(
            f"q-t{number}",
            DOC_T,
            ("tbl_1",),
            question,
            answer_span,
            "table",
            SHA_T,
        )
        for number, (question, answer_span) in enumerate(
            questions[:count], start=1
        )
    )


def _build_table_only_dataset(tmp_path: Path) -> tuple[Path, dict]:
    """Корпус из одного ``ok``-документа, где все чанки табличные."""
    out = tmp_path / "table-only"
    _write_document(
        out,
        document_id=DOC_T,
        markdown=MARKDOWN_T,
        source_sha256="c" * 64,
        chunks=_chunks_table_only(),
    )
    manifest = {
        "schema_version": 1,
        "documents": [
            {
                "document_id": DOC_T,
                "path": "t.md",
                "format": "md",
                "sha256": "3" * 64,
                "size_bytes": len(MARKDOWN_T),
                "parser_route": "dedoc",
            }
        ],
    }
    return out, manifest


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_document(
    out: Path,
    *,
    document_id: str,
    markdown: str,
    source_sha256: str,
    chunks: list[dict],
) -> None:
    extracted = out / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    (extracted / f"{document_id}.md").write_text(markdown, encoding="utf-8")
    _write_json(
        extracted / f"{document_id}.meta.json",
        {
            "schema_version": 1,
            "document_id": document_id,
            "path": f"{document_id}.md",
            "format": "md",
            "source_sha256": source_sha256,
            "markdown_sha256": _sha256(markdown),
            "tree_sha256": None,
            "content_group": _sha256(markdown),
            "status": "ok",
            "error_type": None,
            "error_message": None,
        },
    )
    _write_json(
        out / "chunks" / f"{document_id}.recursive.json",
        {
            "document_id": document_id,
            "document_sha256": _sha256(markdown),
            "chunker": "recursive",
            "chunk_size": 200,
            "overlap": 50,
            "chunks_total": len(chunks),
            "chunks": chunks,
            "chunker_version": 1,
        },
    )


def _label(
    question_id: str,
    document_id: str,
    parent_ids: tuple[str | None, ...],
    question: str,
    answer_span: str,
    question_type: str,
    source_sha256: str,
) -> Label:
    return Label(
        question_id=question_id,
        document_id=document_id,
        parent_ids=parent_ids,
        question=question,
        answer_span=answer_span,
        question_type=question_type,
        source_sha256=source_sha256,
        labeler_model="research-qwen",
        judge_model="judge-qwen",
        judge_verdict="accept",
        prompt_hash="prompt-sha-1",
        created_at="2026-11-02T12:00:00Z",
    )


def _valid_labels() -> tuple[Label, ...]:
    """2 документа × 5 вопросов: doc-a 3/1/1, doc-b 5 text (замены)."""
    return (
        _label(
            "q-a1",
            DOC_A,
            ("h_1",),
            "Кто именно и в какой последовательности принимает товар на склад "
            "и какие документы при этом оформляются со стороны поставщика сегодня",
            "порядок приёмки поставки товаров на склад",
            "text",
            SHA_A,
        ),
        _label(
            "q-a2",
            DOC_A,
            ("h_2",),
            "Кто несёт материальную ответственность при выявлении нехватки?",
            "ответственность кладовщика за недостачу",
            "text",
            SHA_A,
        ),
        _label(
            "q-a3",
            DOC_A,
            ("h_2",),
            "Сколько времени допустимо держать скоропортящиеся продукты на складе?",
            "срок хранения скоропортящихся продуктов не превышает семидесяти "
            "двух часов",
            "text",
            SHA_A,
        ),
        _label(
            "q-a4",
            DOC_A,
            ("h_1",),
            "Какая сумма выручки отражена в отчёте за квартал?",
            "выручка за квартал составила сорок два миллиона рублей",
            "table",
            SHA_A,
        ),
        _label(
            "q-a5",
            DOC_A,
            ("h_1", "h_2"),
            "Какие финансовые показатели приведены и кто отвечает за расхождения?",
            "сорок два миллиона рублей",
            "multi_section",
            SHA_A,
        ),
        _label(
            "q-b1",
            DOC_B,
            ("doc_doc-b",),
            "Какой документ регламентирует планирование отдыха персонала?",
            "сведения о графике отпусков сотрудников",
            "text",
            SHA_B,
        ),
        _label(
            "q-b2",
            DOC_B,
            ("doc_doc-b",),
            "Чьё одобрение требуется для изменения даты отдыха?",
            "перенос отпуска согласуется с руководителем",
            "text",
            SHA_B,
        ),
        _label(
            "q-b3",
            DOC_B,
            ("doc_doc-b",),
            "За сколько времени нужно предупредить об изменении графика?",
            "не позднее чем за две недели",
            "text",
            SHA_B,
        ),
        _label(
            "q-b4",
            DOC_B,
            ("doc_doc-b",),
            "Что выплачивают при увольнении за неотгуленные дни?",
            "компенсация за неиспользованные дни",
            "text",
            SHA_B,
        ),
        _label(
            "q-b5",
            DOC_B,
            (None,),
            "В какой ситуации производится окончательный расчёт с сотрудником?",
            "выплачивается при увольнении работника",
            "text",
            SHA_B,
        ),
    )


def _build_dataset(tmp_path: Path) -> tuple[Path, dict, tuple[Label, ...]]:
    """Синтетический корпус из двух ``ok``-документов и валидные эталоны."""
    out = tmp_path / "local"
    _write_document(
        out,
        document_id=DOC_A,
        markdown=MARKDOWN_A,
        source_sha256=SOURCE_SHA_A,
        chunks=_chunks_a(),
    )
    _write_document(
        out,
        document_id=DOC_B,
        markdown=MARKDOWN_B,
        source_sha256=SOURCE_SHA_B,
        chunks=_chunks_b(),
    )
    manifest = {
        "schema_version": 1,
        "documents": [
            {
                "document_id": DOC_A,
                "path": "a.md",
                "format": "md",
                "sha256": "1" * 64,
                "size_bytes": len(MARKDOWN_A),
                "parser_route": "dedoc",
            },
            {
                "document_id": DOC_B,
                "path": "b.md",
                "format": "md",
                "sha256": "2" * 64,
                "size_bytes": len(MARKDOWN_B),
                "parser_route": "dedoc",
            },
        ],
    }
    return out, manifest, _valid_labels()


def _validate(
    labels,
    out: Path,
    manifest: dict,
    *,
    strict: bool = True,
    write: bool = False,
    profile=None,
) -> tuple[ValidationReport, Path]:
    report = validate_labels(
        labels,
        manifest,
        out / "extracted",
        out / "chunks",
        strict=strict,
        profile=profile,
    )
    target = out / "validation"
    if write:
        write_validation_outputs(target, report)
    return report, target


def _single_rejection(
    tmp_path: Path, labels, *, write: bool = True
) -> tuple[ValidationReport, tuple[dict, ...]]:
    out, manifest, _ = _build_dataset(tmp_path)
    report, target = _validate(labels, out, manifest, write=write)
    rows = read_jsonl(target / REJECTED_FILE) if write else ()
    return report, rows


# ---------------------------------------------------------------------------
# Схема и сериализация
# ---------------------------------------------------------------------------


def test_label_dataclass_has_exactly_required_fields() -> None:
    assert tuple(field.name for field in fields(Label)) == LABELS_REQUIRED_FIELDS
    assert len(LABELS_REQUIRED_FIELDS) == 12
    assert QUESTION_TYPES == ("text", "table", "multi_section")


def test_label_roundtrip_and_stable_order(tmp_path: Path) -> None:
    labels = _valid_labels()
    path = tmp_path / "labels.jsonl"
    write_labels(path, reversed(labels))
    first = path.read_bytes()

    write_labels(path, labels)

    assert path.read_bytes() == first
    rows = read_jsonl(path)
    keys = [(row["document_id"], row["question_id"]) for row in rows]
    assert keys == sorted(keys)
    assert len(rows) == 10
    assert set(rows[0]) == set(LABELS_REQUIRED_FIELDS)
    assert load_labels(path) == tuple(
        sorted(labels, key=lambda label: (label.document_id, label.question_id))
    )
    assert label_from_row(label_to_row(labels[0])) == labels[0]


def test_schema_problem_rejects_bad_structure() -> None:
    row = label_to_row(_valid_labels()[0])
    assert schema_problem(row) is None

    assert schema_problem({}) == (
        "missing required fields: " + ", ".join(LABELS_REQUIRED_FIELDS)
    )
    assert schema_problem({**row, "judge_model": ""}) == (
        "judge_model must be a non-empty string"
    )
    assert schema_problem({**row, "question_type": "list"}) == (
        "question_type must be one of text, table, multi_section"
    )
    assert schema_problem({**row, "source_sha256": "xyz"}) == (
        "source_sha256 must be 64 lowercase hex characters"
    )
    assert schema_problem({**row, "parent_ids": []}) == (
        "parent_ids must not be empty"
    )
    assert schema_problem({**row, "parent_ids": ["h_1", None]}) == (
        "parent_ids must not mix null and section ids"
    )


# ---------------------------------------------------------------------------
# Валидный набор и замены типов
# ---------------------------------------------------------------------------


def test_valid_dataset_is_accepted_and_written(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    report, target = _validate(labels, out, manifest, write=True)

    assert report.rows == 10
    assert report.rejected == ()
    assert report.ok_documents == 2
    assert report.expected_total == 10
    assert report.strict_ok is True
    assert report.distribution_ok is True
    assert dict(report.per_document) == {DOC_A: 5, DOC_B: 5}
    assert dict(report.content_groups) == {SHA_A: 1, SHA_B: 1}
    assert report.skipped_cross_group_pairs == 0
    assert report.audit_agreement is None
    assert report.labels_unreliable is False

    accepted = read_jsonl(target / LABELS_FILE)
    assert len(accepted) == 10
    assert read_jsonl(target / REJECTED_FILE) == ()
    # Doc-a: 3/1/1 без замен; doc-b: 5 text с двумя заменами.
    doc_a_types = [
        row["question_type"] for row in accepted if row["document_id"] == DOC_A
    ]
    assert doc_a_types.count("text") == 3
    assert doc_a_types.count("table") == 1
    assert doc_a_types.count("multi_section") == 1
    assert not any(
        "doc-a" in reason and "type_substitution" in reason
        for reason in report.degraded_reasons
    )


def test_type_substitutions_without_tables_and_sections(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    report, _ = _validate(labels, out, manifest)

    substitutions = [
        reason
        for reason in report.degraded_reasons
        if reason.startswith("type_substitution")
    ]
    assert (
        "type_substitution: doc-b: table->text (no table chunks)"
        in substitutions
    )
    assert (
        "type_substitution: doc-b: multi_section->text "
        "(fewer than 2 parent sections)" in substitutions
    )
    assert report.distribution_ok is True
    assert report.strict_ok is True

    doc_b_types = [
        label.question_type
        for label in report.accepted
        if label.document_id == DOC_B
    ]
    assert doc_b_types == ["text"] * 5


# ---------------------------------------------------------------------------
# B-E8: профиль table_only_document
# ---------------------------------------------------------------------------


def test_table_only_document_accepts_five_table_questions(
    tmp_path: Path,
) -> None:
    out, manifest = _build_table_only_dataset(tmp_path)
    report, _ = _validate(_table_only_labels(), out, manifest)

    assert report.rows == 5
    assert report.rejected == ()
    assert report.ok_documents == 1
    assert report.expected_total == 5
    assert report.strict_ok is True
    assert report.distribution_ok is True
    assert all(label.question_type == "table" for label in report.accepted)
    assert f"table_only_document: {DOC_T}" in report.degraded_reasons
    # Профиль приоритетнее обычных подстановок: для документа их нет.
    assert not any(
        reason.startswith(("type_substitution:", "type_deficit:"))
        and DOC_T in reason
        for reason in report.degraded_reasons
    )


def test_table_only_document_without_five_questions_reports_underrun(
    tmp_path: Path,
) -> None:
    out, manifest = _build_table_only_dataset(tmp_path)
    report, _ = _validate(_table_only_labels(count=4), out, manifest)

    assert report.rows == 4
    assert report.rejected == ()
    assert any(
        reason.startswith(f"doc_underrun: {DOC_T} has 4 of 5")
        for reason in report.degraded_reasons
    )
    assert f"table_only_document: {DOC_T}" in report.degraded_reasons
    assert report.strict_ok is False


def test_table_only_document_is_permissive_safe(tmp_path: Path) -> None:
    out, manifest = _build_table_only_dataset(tmp_path)
    report, _ = _validate(
        _table_only_labels(count=4), out, manifest, strict=False
    )

    assert report.strict is False
    assert report.strict_ok is False
    assert report.rows == 4
    assert f"table_only_document: {DOC_T}" in report.degraded_reasons


def test_mixed_table_and_text_chunks_keep_three_one_one(
    tmp_path: Path,
) -> None:
    """Регресс: таблица + проза — прежняя цель 3/1/1, без профиля."""
    out, manifest, labels = _build_dataset(tmp_path)
    report, _ = _validate(labels, out, manifest)

    doc_a_types = [
        label.question_type
        for label in report.accepted
        if label.document_id == DOC_A
    ]
    assert doc_a_types.count("text") == 3
    assert doc_a_types.count("table") == 1
    assert doc_a_types.count("multi_section") == 1
    assert not any(
        reason.startswith("table_only_document:") and DOC_A in reason
        for reason in report.degraded_reasons
    )
    assert report.rows == 10
    assert report.strict_ok is True


def test_parent_none_uses_all_document_chunks_by_sequence(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    # Span через границу чанков h_1/h_2: возможен только для документной
    # единицы (parent_id=None) — все чанки документа по sequence.
    crossed = replace(
        labels[0],
        parent_ids=(None,),
        answer_span="рублей раздел второй",
        question="Что следует сразу после таблицы с выручкой?",
    )
    report, _ = _validate((crossed, *labels[1:]), out, manifest, write=False)

    assert report.rejected == ()
    assert crossed.question_id in {
        label.question_id for label in report.accepted
    }

    with_parent = replace(crossed, parent_ids=("h_1",))
    rejected_report, rows = _single_rejection(
        tmp_path / "second",
        (with_parent, *labels[1:]),
    )
    assert [row["reason"] for row in rows] == ["span_not_found"]
    assert rejected_report.rows == 9


# ---------------------------------------------------------------------------
# Матрица «нарушение → причина отказа»
# ---------------------------------------------------------------------------


def _replace_label(labels: tuple[Label, ...], index: int, **changes) -> tuple:
    return tuple(
        replace(label, **changes) if position == index else label
        for position, label in enumerate(labels)
    )


def test_duplicate_question_id_is_rejected(tmp_path: Path) -> None:
    labels = _replace_label(
        _valid_labels(), 1, question_id="q-a1"
    )
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["duplicate_question_id"]
    assert rows[0]["question_id"] == "q-a1"
    assert report.rows == 9


def test_span_not_found_in_parent(tmp_path: Path) -> None:
    labels = _replace_label(
        _valid_labels(), 0, answer_span="фраза которой нет в документе"
    )
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["span_not_found"]
    assert report.rows == 9


def test_span_from_another_document_is_rejected(tmp_path: Path) -> None:
    labels = _replace_label(
        _valid_labels(),
        0,
        answer_span="сведения о графике отпусков сотрудников",
    )
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["span_not_found"]
    assert report.rows == 9


def test_judge_verdict_must_be_accept(tmp_path: Path) -> None:
    labels = _replace_label(_valid_labels(), 1, judge_verdict="reject")
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["judge_verdict"]
    assert "expected 'accept'" in rows[0]["details"]
    assert report.rows == 9


def test_six_questions_per_document_is_rejected(tmp_path: Path) -> None:
    extra = _label(
        "q-a6",
        DOC_A,
        ("h_1",),
        "Какие условия хранения определены для товаров на складе?",
        "порядок приёмки поставки товаров на склад",
        "text",
        SHA_A,
    )
    report, rows = _single_rejection(
        tmp_path, (*_valid_labels(), extra)
    )

    assert [row["reason"] for row in rows] == ["too_many_questions"]
    assert rows[0]["question_id"] == "q-a6"
    assert report.rows == 10


def test_source_sha256_mismatch_is_rejected(tmp_path: Path) -> None:
    labels = _replace_label(_valid_labels(), 2, source_sha256="c" * 64)
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["source_sha256_mismatch"]
    assert report.rows == 9


def test_label_source_sha256_must_match_markdown_not_source_file(
    tmp_path: Path,
) -> None:
    """REQ-4: провенанс — sha256 выгрузки, а не исходного файла."""
    # Валидный набор использует SHA_A = markdown_sha256 и проходит (см.
    # test_valid_dataset_is_accepted_and_written). Хэш исходного файла
    # (SOURCE_SHA_A) при наличии markdown_sha256 — уже нарушение.
    labels = _replace_label(
        _valid_labels(), 0, source_sha256=SOURCE_SHA_A
    )
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["source_sha256_mismatch"]
    assert "markdown_sha256" in rows[0]["details"]
    assert report.rows == 9


def test_same_content_group_allows_similar_questions(tmp_path: Path) -> None:
    """RISK-13: одинаковый Markdown — кросс-документные Jaccard-пары пропущены."""
    out, manifest, labels = _build_dataset(tmp_path)
    _write_document(
        out,
        document_id=DOC_C,
        markdown=MARKDOWN_A,
        source_sha256="c" * 64,
        chunks=_chunks_a(),
    )
    extended_manifest = {
        **manifest,
        "documents": [
            *manifest["documents"],
            {
                "document_id": DOC_C,
                "path": "c.md",
                "format": "md",
                "sha256": "3" * 64,
                "size_bytes": len(MARKDOWN_A),
                "parser_route": "dedoc",
            },
        ],
    }
    labels_c = tuple(
        replace(
            label,
            document_id=DOC_C,
            question_id=label.question_id.replace("q-a", "q-c"),
        )
        for label in labels
        if label.document_id == DOC_A
    )

    report, _ = _validate((*labels, *labels_c), out, extended_manifest)

    assert report.rejected == ()
    assert report.rows == 15
    assert report.strict_ok is True
    assert dict(report.content_groups) == {SHA_A: 2, SHA_B: 1}
    assert report.skipped_cross_group_pairs > 0


def test_different_content_groups_still_reject_near_duplicates(
    tmp_path: Path,
) -> None:
    """Разные content_group: Jaccard >= 0.9 по-прежнему блокирует пару."""
    labels = _valid_labels()
    near_duplicate = replace(
        labels[5],
        question=labels[0].question + " дополнительно",
        answer_span="сведения о графике отпусков сотрудников",
    )
    mutated = (*labels[:5], near_duplicate, *labels[6:])

    report, rows = _single_rejection(tmp_path, mutated)

    assert [row["reason"] for row in rows] == ["duplicate_question"]
    similarity = float(rows[0]["details"].split("=")[1].split()[0])
    assert similarity >= JACCARD_THRESHOLD
    assert report.rows == 9


def test_missing_markdown_sha256_falls_back_to_source_with_degraded_reason(
    tmp_path: Path,
) -> None:
    """Старые артефакты: fallback на source_sha256 не падает и деградирует."""
    out, manifest, labels = _build_dataset(tmp_path)
    meta_path = out / "extracted" / f"{DOC_A}.meta.json"
    meta = read_json(meta_path)
    meta.pop("markdown_sha256")
    _write_json(meta_path, meta)
    labels = tuple(
        replace(label, source_sha256=SOURCE_SHA_A)
        if label.document_id == DOC_A
        else label
        for label in labels
    )

    report, _ = _validate(labels, out, manifest)

    assert report.rejected == ()
    assert report.rows == 10
    assert any(
        reason.startswith("source_sha256_fallback")
        for reason in report.degraded_reasons
    )
    assert SHA_A not in report.content_groups


def test_question_jaccard_above_threshold_is_rejected(tmp_path: Path) -> None:
    labels = _valid_labels()
    near_duplicate = replace(
        labels[1], question=labels[0].question + " дополнительно"
    )
    report, rows = _single_rejection(
        tmp_path, (labels[0], near_duplicate, *labels[2:])
    )

    assert [row["reason"] for row in rows] == ["duplicate_question"]
    assert rows[0]["details"].startswith("jaccard=")
    similarity = float(rows[0]["details"].split("=")[1].split()[0])
    assert similarity >= JACCARD_THRESHOLD
    assert report.rows == 9


def test_trivial_answer_span_is_rejected(tmp_path: Path) -> None:
    labels = _valid_labels()
    trivial = replace(
        labels[2], question=labels[2].answer_span + "?"
    )
    report, rows = _single_rejection(
        tmp_path, (*labels[:2], trivial, *labels[3:])
    )

    assert [row["reason"] for row in rows] == ["trivial_answer"]
    share = float(
        rows[0]["details"].split("share in question is ")[1].split()[0]
    )
    assert share >= TRIVIAL_SHARE_THRESHOLD
    assert report.rows == 9


def test_unknown_parent_is_rejected(tmp_path: Path) -> None:
    labels = _replace_label(_valid_labels(), 0, parent_ids=("h_99",))
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["parent_unknown"]
    assert "h_99" in rows[0]["details"]
    assert report.rows == 9


def test_unknown_document_is_rejected(tmp_path: Path) -> None:
    labels = _replace_label(
        _valid_labels(), 0, document_id="doc-missing"
    )
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == ["document_unknown"]
    assert report.rows == 9


def test_missing_chunks_artifact_is_rejected(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    (out / "chunks" / f"{DOC_B}.recursive.json").unlink()

    report, target = _validate(labels, out, manifest, write=True)
    rows = read_jsonl(target / REJECTED_FILE)

    assert {row["reason"] for row in rows} == {"chunks_missing"}
    assert len(rows) == 5
    assert report.rows == 5


def test_empty_recursive_falls_back_to_token_artifact(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    recursive_path = out / "chunks" / f"{DOC_B}.recursive.json"
    artifact = read_json(recursive_path)
    _write_json(recursive_path, {**artifact, "chunks": [], "chunks_total": 0})
    _write_json(
        out / "chunks" / f"{DOC_B}.token.json",
        {**artifact, "chunker": "token"},
    )

    report, _ = _validate(labels, out, manifest)

    assert report.rejected == ()
    assert report.rows == 10
    assert report.strict_ok is True


def test_wrong_type_distribution_is_rejected(tmp_path: Path) -> None:
    labels = tuple(
        replace(label, question_type="text")
        if label.document_id == DOC_A and label.question_type != "text"
        else label
        for label in _valid_labels()
    )
    report, rows = _single_rejection(tmp_path, labels)

    assert [row["reason"] for row in rows] == [
        "type_distribution",
        "type_distribution",
    ]
    assert report.distribution_ok is False
    assert report.rows == 8
    assert any(
        reason.startswith("type_deficit: doc-a: table")
        for reason in report.degraded_reasons
    )


def test_load_labels_reports_schema_error_with_row_number(tmp_path: Path) -> None:
    row = label_to_row(_valid_labels()[0])
    path = tmp_path / "labels.jsonl"
    path.write_text(
        json.dumps({key: row[key] for key in row if key != "answer_span"})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(EvalDataError) as excinfo:
        load_labels(path)
    assert "missing required fields" in str(excinfo.value)
    assert "Раздел" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Аудит (REQ-26)
# ---------------------------------------------------------------------------


def _standalone_labels(count: int) -> tuple[Label, ...]:
    return tuple(
        _label(
            f"q-{number:04d}",
            f"doc-{number % 4}",
            ("h_1",),
            f"Вопрос номер {number} про процедуру {number * 7}?",
            f"уникальный фрагмент {number}",
            "text",
            SHA_A,
        )
        for number in range(count)
    )


def test_sample_size_uses_ceil_and_minimum_one() -> None:
    assert sample_size(140) == 14
    assert sample_size(100) == 10
    assert sample_size(101) == 11
    assert sample_size(5) == 1
    assert sample_size(0) == 0
    with pytest.raises(ValueError):
        sample_size(10, fraction=0.0)


def test_sample_audit_is_deterministic() -> None:
    labels = _standalone_labels(140)
    first = sample_audit(labels)
    second = sample_audit(tuple(reversed(labels)))

    assert len(first) == 14
    assert first == second
    assert [
        (label.document_id, label.question_id) for label in first
    ] == sorted(
        (label.document_id, label.question_id) for label in first
    )
    assert sample_audit(labels, fraction=1.0) == tuple(sorted(
        labels, key=lambda label: (label.document_id, label.question_id)
    ))
    assert sample_audit(()) == ()


def test_audit_agreement_and_unreliable_flag(tmp_path: Path) -> None:
    rows = [
        {
            "question_id": f"q-{number}",
            "auditor": "owner",
            "verdict": "agree",
            "comment": "",
            "audited_at": "2026-11-02T12:00:00Z",
        }
        for number in range(9)
    ]
    rows.append(
        {
            "question_id": "q-9",
            "auditor": "owner",
            "verdict": "disagree",
            "comment": "",
            "audited_at": "2026-11-02T12:00:00Z",
        }
    )

    assert audit_agreement(rows) == pytest.approx(0.9)
    assert audited_count(rows) == 10
    assert audit_agreement([]) == 0.0
    assert audited_count(audit_template(_valid_labels())) == 0
    assert all(row["verdict"] == "" for row in audit_template(_valid_labels()))

    out, manifest, labels = _build_dataset(tmp_path)
    report, _ = _validate(labels, out, manifest)
    assert report.with_audit_agreement(0.9).labels_unreliable is False
    assert report.with_audit_agreement(0.89).labels_unreliable is True
    assert report.with_audit_agreement(
        AUDIT_AGREEMENT_THRESHOLD
    ).labels_unreliable is False


def test_audit_template_preserves_existing_verdicts(tmp_path: Path) -> None:
    path = tmp_path / "labels_audit.jsonl"
    sample = sample_audit(_standalone_labels(100))
    assert len(sample) == 10
    write_audit_template(path, sample)

    rows = read_jsonl(path)
    assert len(rows) == 10
    assert set(rows[0]) == {
        "question_id",
        "auditor",
        "verdict",
        "comment",
        "audited_at",
    }
    audited = {
        **rows[0],
        "verdict": "agree",
        "comment": "проверено",
        "audited_at": "2026-11-02T13:00:00Z",
    }
    path.write_text(
        json.dumps(audited, ensure_ascii=False) + "\n"
        + "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows[1:]
        ),
        encoding="utf-8",
    )

    write_audit_template(path, sample)

    preserved = {
        row["question_id"]: row for row in read_jsonl(path)
    }
    assert preserved[audited["question_id"]]["verdict"] == "agree"
    assert preserved[audited["question_id"]]["comment"] == "проверено"
    assert all(row["verdict"] in ("", *AUDIT_VERDICTS) for row in preserved.values())


# ---------------------------------------------------------------------------
# CLI: коды 0/2 и понятные сообщения
# ---------------------------------------------------------------------------


def _cli_validate(
    labels_path: Path,
    manifest_path: Path,
    out: Path,
    *extra: str,
) -> int:
    return cli_main(
        [
            "validate-labels",
            "--labels",
            str(labels_path),
            "--manifest",
            str(manifest_path),
            "--extracted",
            str(out / "extracted"),
            "--chunks",
            str(out / "chunks"),
            "--out",
            str(out / "cli-out"),
            *extra,
        ]
    )


def test_cli_empty_labels_returns_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, manifest, _ = _build_dataset(tmp_path)
    labels_path = out / LABELS_FILE
    labels_path.write_text("", encoding="utf-8")
    _write_json(out / "manifest.json", manifest)

    code = _cli_validate(labels_path, out / "manifest.json", out)

    captured = capsys.readouterr()
    assert code == 2
    assert "labels are empty" in captured.err
    assert "Traceback" not in captured.err
    assert not (out / "cli-out" / LABELS_FILE).exists()


def test_cli_missing_labels_returns_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, manifest, _ = _build_dataset(tmp_path)
    _write_json(out / "manifest.json", manifest)

    code = _cli_validate(out / "absent.jsonl", out / "manifest.json", out)

    captured = capsys.readouterr()
    assert code == 2
    assert "cannot read labels" in captured.err


def test_cli_strict_and_permissive_on_partial_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    _write_json(out / "manifest.json", manifest)
    write_labels(
        out / LABELS_FILE,
        [label for label in labels if label.document_id == DOC_A],
    )

    strict_code = _cli_validate(out / LABELS_FILE, out / "manifest.json", out)
    strict_out = capsys.readouterr()
    assert strict_code == 2
    assert "strict_ok=False" in strict_out.out
    assert len(read_jsonl(out / "cli-out" / LABELS_FILE)) == 5

    permissive_code = _cli_validate(
        out / LABELS_FILE, out / "manifest.json", out, "--permissive"
    )
    permissive_out = capsys.readouterr()
    assert permissive_code == 0
    assert "degraded=" in permissive_out.out
    assert "strict=False" in permissive_out.out
    assert len(read_jsonl(out / "cli-out" / REJECTED_FILE)) == 0


def test_cli_valid_labels_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    _write_json(out / "manifest.json", manifest)
    write_labels(out / LABELS_FILE, labels)

    code = _cli_validate(out / LABELS_FILE, out / "manifest.json", out)

    captured = capsys.readouterr()
    assert code == 0
    assert "accepted=10" in captured.out
    assert "strict_ok=True" in captured.out


def test_cli_sample_audit_writes_template(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _, labels = _build_dataset(tmp_path)
    write_labels(out / LABELS_FILE, labels)
    audit_path = out / "labels_audit.jsonl"

    code = cli_main(
        [
            "sample-audit",
            "--labels",
            str(out / LABELS_FILE),
            "--out",
            str(audit_path),
            "--seed",
            "42",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "sampled=1 of 10" in captured.out
    rows = read_jsonl(audit_path)
    assert len(rows) == 1
    assert rows[0]["auditor"] == "owner"
    assert rows[0]["verdict"] == ""
    assert rows[0]["question_id"] in {
        label.question_id for label in labels
    }


def test_validation_report_serializes_without_document_text(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    report, _ = _validate(labels, out, manifest)
    payload = report.to_dict()

    assert payload["rows"] == 10
    assert payload["strict_ok"] is True
    assert payload["labels_unreliable"] is False
    assert payload["per_document"] == {DOC_A: 5, DOC_B: 5}
    serialized = json.dumps(payload, ensure_ascii=False)
    assert "Раздел первый" not in serialized
    assert "выручка" not in serialized.lower()


def test_validate_labels_rejects_non_label_items(tmp_path: Path) -> None:
    out, manifest, _ = _build_dataset(tmp_path)
    with pytest.raises(TypeError):
        validate_labels(
            (42,), manifest, out / "extracted", out / "chunks"
        )


def test_document_not_ok_is_rejected(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    meta_path = out / "extracted" / f"{DOC_B}.meta.json"
    meta = read_json(meta_path)
    _write_json(meta_path, {**meta, "status": "failed"})

    report, target = _validate(labels, out, manifest, write=True)
    rows = read_jsonl(target / REJECTED_FILE)
    reasons = [row["reason"] for row in rows]
    # Пять вопросов doc-b отклонены, doc-a остаётся недобором.
    assert reasons == ["document_not_ok"] * 5
    assert report.rows == 5
    assert report.ok_documents == 1


def test_document_not_ok_message_has_no_text(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    meta_path = out / "extracted" / f"{DOC_A}.meta.json"
    meta = read_json(meta_path)
    _write_json(meta_path, {**meta, "status": "skipped"})

    report, target = _validate(labels, out, manifest, write=True)
    rows = read_jsonl(target / REJECTED_FILE)
    assert rows
    details = " ".join(row["details"] for row in rows)
    assert "Раздел" not in details
    assert "skipped" in details


def test_target_per_document_is_five() -> None:
    assert TARGET_PER_DOCUMENT == 5


def test_missing_documents_are_reported_in_permissive_mode(tmp_path: Path) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    report, _ = _validate(
        tuple(label for label in labels if label.document_id == DOC_A),
        out,
        manifest,
        strict=False,
    )

    assert report.strict_ok is False
    assert report.rows == 5
    assert any(
        reason.startswith("missing_documents:") for reason in report.degraded_reasons
    )


def test_uuid_document_ids_are_supported(tmp_path: Path) -> None:
    """Артефакты E2-T3 используют uuid-строки; валидатор не зависит от формата."""
    document_id = str(uuid.uuid4())
    out = tmp_path / "local"
    _write_document(
        out,
        document_id=document_id,
        markdown=MARKDOWN_A,
        source_sha256=SHA_A,
        chunks=_chunks_a(),
    )
    manifest = {
        "documents": [{"document_id": document_id, "path": "a.md", "format": "md"}]
    }
    labels = tuple(
        replace(
            label,
            question_id=label.question_id.replace("q-a", "q-u"),
            document_id=document_id,
        )
        for label in _valid_labels()
        if label.document_id == DOC_A
    )

    report, _ = _validate(labels, out, manifest)

    assert report.rejected == ()
    assert report.rows == 5
    assert report.strict_ok is True


# ---------------------------------------------------------------------------
# E2-T4d: явный профиль документа (profile_override)
# ---------------------------------------------------------------------------


def _profile_document(
    document_id: str,
    targets: dict[str, int],
    reason_code: str = "no_cross_section_answer",
) -> dict:
    """Запись профиля в формате ``labels_profile.json``."""
    return {
        "document_id": document_id,
        "targets": targets,
        "reason_code": reason_code,
    }


def _write_profile(
    path: Path,
    documents: list[dict],
    *,
    schema_version: int = PROFILE_SCHEMA_VERSION,
) -> None:
    _write_json(
        path,
        {"schema_version": schema_version, "documents": documents},
    )


#: doc-a под профилем 4 text / 1 table / 0 multi_section: ``q-a5`` — ``text``.
PROFILE_DOC_A = DocumentProfile(
    DOC_A,
    {"text": 4, "table": 1, "multi_section": 0},
    "no_cross_section_answer",
)


def _doc_a_profile_labels() -> tuple[Label, ...]:
    """doc-a: 4 text + 1 table, ``multi_section`` нет — цель профиля 4/1/0."""
    return tuple(
        replace(label, question_type="text")
        if label.question_id == "q-a5"
        else label
        for label in _valid_labels()
    )


def test_profile_override_shifts_multi_section_deficit_to_text(
    tmp_path: Path,
) -> None:
    out, manifest, _ = _build_dataset(tmp_path)
    report, _ = _validate(
        _doc_a_profile_labels(),
        out,
        manifest,
        profile={DOC_A: PROFILE_DOC_A},
    )

    assert report.rows == 10
    assert report.rejected == ()
    assert report.strict_ok is True
    assert report.distribution_ok is True
    assert (
        "profile_override: doc-a: no_cross_section_answer "
        "(text=4, table=1, multi_section=0)" in report.degraded_reasons
    )
    doc_a_types = [
        label.question_type
        for label in report.accepted
        if label.document_id == DOC_A
    ]
    assert doc_a_types.count("text") == 4
    assert doc_a_types.count("table") == 1
    assert doc_a_types.count("multi_section") == 0
    # Профиль вытесняет обычные подстановки этого документа.
    assert not any(
        reason.startswith(("type_substitution:", "type_deficit:"))
        and DOC_A in reason
        for reason in report.degraded_reasons
    )


def test_profile_override_replaces_automatic_substitutions(
    tmp_path: Path,
) -> None:
    """doc-b (5 text) получает профиль: подстановки заменяются одной записью."""
    out, manifest, _ = _build_dataset(tmp_path)
    profile = {
        DOC_B: DocumentProfile(
            DOC_B,
            {"text": 5, "table": 0, "multi_section": 0},
            "no_cross_section_answer",
        )
    }
    report, _ = _validate(_valid_labels(), out, manifest, profile=profile)

    assert report.rows == 10
    assert report.strict_ok is True
    assert report.distribution_ok is True
    overrides = [
        reason
        for reason in report.degraded_reasons
        if reason.startswith("profile_override:")
    ]
    assert overrides == [
        "profile_override: doc-b: no_cross_section_answer "
        "(text=5, table=0, multi_section=0)"
    ]
    assert not any(
        reason.startswith("type_substitution:") and DOC_B in reason
        for reason in report.degraded_reasons
    )


def test_document_without_profile_entry_keeps_previous_verdicts(
    tmp_path: Path,
) -> None:
    """Регресс: профиль одного документа не меняет вердикты остальных."""
    out, manifest, labels = _build_dataset(tmp_path)
    baseline, _ = _validate(labels, out, manifest)
    profiled, _ = _validate(
        labels,
        out,
        manifest,
        profile={
            DOC_B: DocumentProfile(
                DOC_B,
                {"text": 5, "table": 0, "multi_section": 0},
                "no_cross_section_answer",
            )
        },
    )

    assert profiled.rows == baseline.rows == 10
    assert profiled.rejected == baseline.rejected == ()
    assert [
        label for label in profiled.accepted if label.document_id == DOC_A
    ] == [label for label in baseline.accepted if label.document_id == DOC_A]


def test_table_only_document_wins_over_explicit_profile(tmp_path: Path) -> None:
    """Приоритет B-E8: ``table_only_document`` > ``profile_override``."""
    out, manifest = _build_table_only_dataset(tmp_path)
    report, _ = _validate(
        _table_only_labels(),
        out,
        manifest,
        profile={
            DOC_T: DocumentProfile(
                DOC_T, {"text": 5}, "no_cross_section_answer"
            )
        },
    )

    assert report.rows == 5
    assert report.rejected == ()
    assert report.strict_ok is True
    assert f"table_only_document: {DOC_T}" in report.degraded_reasons
    assert not any(
        reason.startswith("profile_override:")
        for reason in report.degraded_reasons
    )


def test_load_profile_missing_targets_are_normalized_to_zero(
    tmp_path: Path,
) -> None:
    path = tmp_path / "labels_profile.json"
    _write_profile(path, [_profile_document(DOC_A, {"text": 5})])

    profiles = load_profile(path, document_ids={DOC_A, DOC_B})
    profile = profiles[DOC_A]

    assert set(profiles) == {DOC_A}
    assert dict(profile.targets) == {
        "text": 5,
        "table": 0,
        "multi_section": 0,
    }
    assert profile.reason_code == "no_cross_section_answer"
    with pytest.raises(TypeError):
        profiles[DOC_B] = profile  # type: ignore[index]
    with pytest.raises(TypeError):
        profile.targets["text"] = 0  # type: ignore[index]
    with pytest.raises(AttributeError):
        profile.reason_code = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("documents", "schema_version", "fragment"),
    [
        ([], 2, "schema_version must be 1"),
        (
            [_profile_document("doc-zzz", {"text": 5})],
            PROFILE_SCHEMA_VERSION,
            "is not in the manifest",
        ),
        (
            [
                _profile_document(
                    DOC_A,
                    {"text": 4, "table": 1, "multi_section": 0, "list": 1},
                )
            ],
            PROFILE_SCHEMA_VERSION,
            "unknown question types: list",
        ),
        (
            [_profile_document(DOC_A, {"text": 3, "table": 1, "multi_section": 0})],
            PROFILE_SCHEMA_VERSION,
            "sum to 4, expected 5",
        ),
        (
            [_profile_document(DOC_A, {"text": 6, "table": -1, "multi_section": 0})],
            PROFILE_SCHEMA_VERSION,
            "must be non-negative",
        ),
        (
            [_profile_document(DOC_A, {"text": 5}, reason_code="")],
            PROFILE_SCHEMA_VERSION,
            "empty 'reason_code'",
        ),
        (
            [_profile_document(DOC_A, {"text": 5}, reason_code="Bad Code")],
            PROFILE_SCHEMA_VERSION,
            "reason_code must match",
        ),
        (
            [
                _profile_document(DOC_A, {"text": 5}),
                _profile_document(DOC_A, {"text": 5}),
            ],
            PROFILE_SCHEMA_VERSION,
            "duplicate document_id",
        ),
    ],
)
def test_load_profile_rejects_invalid_files(
    tmp_path: Path,
    documents: list[dict],
    schema_version: int,
    fragment: str,
) -> None:
    path = tmp_path / "labels_profile.json"
    _write_profile(path, documents, schema_version=schema_version)

    with pytest.raises(ValueError) as excinfo:
        load_profile(path, document_ids={DOC_A, DOC_B})

    assert fragment in str(excinfo.value)


def test_load_profile_rejects_malformed_documents_list(
    tmp_path: Path,
) -> None:
    path = tmp_path / "labels_profile.json"
    _write_json(path, [])
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_profile(path)

    _write_json(path, {"schema_version": PROFILE_SCHEMA_VERSION})
    with pytest.raises(ValueError, match="documents list"):
        load_profile(path)

    _write_profile(path, ["not-an-object"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must be an object"):
        load_profile(path)

    _write_json(
        path,
        {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "documents": [{"targets": {"text": 5}, "reason_code": "code"}],
        },
    )
    with pytest.raises(ValueError, match="missing 'document_id'"):
        load_profile(path)

    _write_json(
        path,
        {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "documents": [
                {"document_id": DOC_A, "targets": 5, "reason_code": "code"}
            ],
        },
    )
    with pytest.raises(ValueError, match="missing 'targets'"):
        load_profile(path)

    _write_json(
        path,
        {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "documents": [
                {
                    "document_id": DOC_A,
                    "targets": {"text": "5"},
                    "reason_code": "code",
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="must be int"):
        load_profile(path)


def test_document_profile_rejects_empty_id_and_non_mapping_targets() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        DocumentProfile("  ", {"text": 5}, "no_cross_section_answer")
    with pytest.raises(ValueError, match="must be a mapping"):
        DocumentProfile(DOC_A, 5, "no_cross_section_answer")  # type: ignore[arg-type]


def test_validate_labels_rejects_profile_inconsistencies(
    tmp_path: Path,
) -> None:
    out, manifest, labels = _build_dataset(tmp_path)
    extracted = out / "extracted"
    chunks = out / "chunks"

    with pytest.raises(TypeError, match="profile must be a mapping"):
        validate_labels(
            labels, manifest, extracted, chunks, profile=[]  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError, match="DocumentProfile"):
        validate_labels(
            labels,
            manifest,
            extracted,
            chunks,
            profile={DOC_A: {"text": 5}},  # type: ignore[dict-item]
        )

    with pytest.raises(ValueError, match="not in the manifest"):
        validate_labels(
            labels,
            manifest,
            extracted,
            chunks,
            profile={
                "doc-zzz": DocumentProfile(
                    "doc-zzz", {"text": 5}, "no_cross_section_answer"
                )
            },
        )

    with pytest.raises(ValueError, match="does not match"):
        validate_labels(
            labels,
            manifest,
            extracted,
            chunks,
            profile={
                DOC_A: DocumentProfile(
                    DOC_B, {"text": 5}, "no_cross_section_answer"
                )
            },
        )

    with pytest.raises(ValueError, match="expected 3"):
        validate_labels(
            labels,
            manifest,
            extracted,
            chunks,
            target_per_document=3,
            profile={DOC_A: PROFILE_DOC_A},
        )


def test_cli_profile_flag_applies_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, manifest, _ = _build_dataset(tmp_path)
    _write_json(out / "manifest.json", manifest)
    write_labels(out / LABELS_FILE, _doc_a_profile_labels())
    profile_path = out / "labels_profile.json"
    _write_profile(
        profile_path,
        [_profile_document(DOC_A, {"text": 4, "table": 1, "multi_section": 0})],
    )

    code = _cli_validate(
        out / LABELS_FILE,
        out / "manifest.json",
        out,
        "--profile",
        str(profile_path),
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "accepted=10" in captured.out
    assert "strict_ok=True" in captured.out
    assert len(read_jsonl(out / "cli-out" / LABELS_FILE)) == 10


def test_cli_invalid_profile_returns_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, manifest, _ = _build_dataset(tmp_path)
    _write_json(out / "manifest.json", manifest)
    write_labels(out / LABELS_FILE, _valid_labels())
    profile_path = out / "labels_profile.json"
    _write_profile(
        profile_path,
        [
            _profile_document(
                DOC_A, {"text": 4, "table": 1, "multi_section": 1}
            )
        ],
    )

    code = _cli_validate(
        out / LABELS_FILE,
        out / "manifest.json",
        out,
        "--profile",
        str(profile_path),
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "profile targets for 'doc-a' sum to 6, expected 5" in captured.err
    assert "Traceback" not in captured.err
