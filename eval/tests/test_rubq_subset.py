"""Тесты детерминированной подвыборки RuBQ 2.0 (E4-T1, REQ-12/REQ-14).

Все фикстуры — синтетические и живут в памяти: сеть, raw-файлы и Qdrant не
нужны. Проверяются фильтры F1–F5, tie-break, детерминизм, состав корпуса,
qrels (``rel=1``/``rel=0``), недобор и валидация ``load``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import eval.rubq.subset as subset_module
from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl
from eval.rubq.io import (
    PASSAGES_FILE,
    QRELS_FILE,
    QUERIES_FILE,
    META_FILE,
    write_subset,
)
from eval.rubq.load import load_subset
from eval.rubq.subset import RubqSubsetError, build_subset, canonical_subset_sha256

LONG = "Достаточно длинный текст параграфа для прохождения порога филлера."
SHORT = "Коротко."


def _paragraph(uid: int, text: str | None = None, page_id: int | None = None) -> dict:
    return {
        "uid": uid,
        "ru_wiki_pageid": 10_000 + uid if page_id is None else page_id,
        "text": f"{LONG} Номер {uid}." if text is None else text,
    }


def _question(
    uid: int,
    text: str,
    gold: list[int],
    related: list[int] | None = None,
    tags: list[str] | None = None,
) -> dict:
    return {
        "uid": uid,
        "question_text": text,
        "answer_text": f"ответ-{uid}",
        "paragraphs_uids": {
            "with_answer": list(gold),
            "all_related": list(gold if related is None else related),
        },
        "tags": ["1-hop"] if tags is None else list(tags),
    }


def small_paragraphs() -> list[dict]:
    paragraphs = [_paragraph(uid) for uid in range(1, 13)]
    paragraphs.extend([_paragraph(uid) for uid in (14, 15)])
    # 7 — короткий золотой (должен остаться), 13 — короткий филлер (исключается).
    paragraphs[6] = _paragraph(7, text=SHORT)
    paragraphs.append(_paragraph(13, text=SHORT))
    return paragraphs


def small_questions() -> list[dict]:
    return [
        # q10 — дубль по тексту с q5; остаётся меньший uid 5 (F5).
        _question(10, "Вопрос первый про золото?", [1, 2], [1, 2, 3, 4]),
        _question(5, "  вопрос   первый про золото? ", [1, 2], [1, 2, 3, 4]),
        _question(20, "Вопрос второй про серебро?", [5], [5, 6]),
        _question(30, "Вопрос третий про короткий ответ?", [7], [7, 8]),
        _question(40, "Вопрос без ответа?", [], [9]),  # F1
        _question(60, "   ", [9]),  # F2
        _question(70, "What is gold?", [10]),  # F3
        _question(80, "Вопрос с отсутствующим золотым?", [9999]),  # F4
    ]


def build_small(**kwargs):
    params = {
        "target_queries": 3,
        "target_passages": 14,
    }
    params.update(kwargs)
    return build_subset(small_paragraphs(), small_questions(), **params)


RAW_FILES = {
    "RuBQ_2.0_paragraphs.json": "a" * 64,
    "RuBQ_2.0_dev.json": "b" * 64,
}


# --- фильтры и состав ------------------------------------------------------


def test_filters_f1_f5_and_usable_pool() -> None:
    result = build_small()
    assert result.usable_pool == 3
    assert dict(result.rejected) == {
        "duplicate_text": 1,
        "no_with_answer": 1,
        "empty_text": 1,
        "not_ru": 1,
        "gold_missing": 1,
    }
    assert {question["uid"] for question in result.questions} == {5, 20, 30}


def test_duplicate_text_keeps_smaller_uid() -> None:
    result = build_small()
    selected = {question["uid"] for question in result.questions}
    assert 5 in selected
    assert 10 not in selected


def test_tie_break_uses_numeric_uid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subset_module, "h", lambda *parts: "0" * 64)
    result = build_subset(
        small_paragraphs(),
        small_questions(),
        target_queries=2,
        target_passages=10,
    )
    assert {question["uid"] for question in result.questions} == {5, 20}


def test_gold_hard_negatives_fillers_are_disjoint_and_complete() -> None:
    result = build_small()
    assert set(result.gold) == {1, 2, 5, 7}
    assert set(result.hard_negatives) == {3, 4, 6, 8}
    assert set(result.fillers) == {9, 10, 11, 12, 14, 15}
    assert len(result.gold) + len(result.hard_negatives) + len(result.fillers) == 14
    # Короткий золотой 7 остаётся, короткий филлер 13 исключён.
    assert 7 in result.gold
    assert 13 not in result.fillers


def test_all_gold_of_selected_questions_are_in_corpus() -> None:
    result = build_small()
    corpus = set(result.gold) | set(result.hard_negatives) | set(result.fillers)
    positives_by_query: dict[str, set[int]] = {}
    for query_id, passage_id, rel in result.qrels:
        assert rel == 1
        assert int(passage_id) in corpus
        positives_by_query.setdefault(query_id, set()).add(int(passage_id))
    assert set(positives_by_query) == {"5", "20", "30"}
    assert all(positives_by_query.values())


def test_not_enough_fillers_raises() -> None:
    with pytest.raises(RubqSubsetError, match="not enough fillers"):
        build_small(target_passages=15)


def test_not_enough_usable_questions_raises() -> None:
    with pytest.raises(RubqSubsetError, match="usable questions"):
        build_small(target_queries=4)


def test_duplicate_paragraph_uid_raises() -> None:
    paragraphs = small_paragraphs()
    paragraphs.append(dict(paragraphs[0]))
    with pytest.raises(RubqSubsetError, match="duplicate paragraph uid"):
        build_subset(paragraphs, small_questions(), target_queries=3, target_passages=14)


# --- детерминизм -----------------------------------------------------------


def test_two_runs_have_same_subset_sha256() -> None:
    first = build_small()
    second = build_small()
    assert first.subset_sha256 == second.subset_sha256
    assert first.subset_sha256 == canonical_subset_sha256(
        [str(uid) for uid in sorted(first.gold + first.hard_negatives + first.fillers)],
        [str(question["uid"]) for question in first.questions],
        first.qrels,
    )


def test_input_order_does_not_change_subset_sha256() -> None:
    straight = build_small()
    reversed_input = build_subset(
        list(reversed(small_paragraphs())),
        list(reversed(small_questions())),
        target_queries=3,
        target_passages=14,
    )
    assert straight.subset_sha256 == reversed_input.subset_sha256


# --- артефакты и qrels -----------------------------------------------------


def test_write_subset_meta_counts_and_qrels(tmp_path: Path) -> None:
    result = build_small()
    meta = write_subset(
        tmp_path,
        paragraphs=small_paragraphs(),
        result=result,
        raw_files_sha256=RAW_FILES,
        target_queries=3,
        target_passages=14,
    )

    counts = meta["counts"]
    assert counts["queries"] == 3
    assert counts["passages"] == 14
    assert counts["gold_passages"] == 4
    assert counts["hard_negatives"] == 4
    assert counts["fillers"] == 6
    assert counts["negatives"] == 10
    assert counts["qrels_rows"] == 8
    assert counts["qrels_positive_rows"] == 4
    assert meta["source"]["license"] == "CC BY-SA 4.0"
    assert meta["source"]["repo"].startswith("https://github.com/")
    assert meta["seed"] == 42
    assert meta["hash"]["subset_sha256"] == result.subset_sha256
    assert set(meta["hash"]["files_sha256"]) == {
        PASSAGES_FILE,
        QUERIES_FILE,
        QRELS_FILE,
    }
    assert set(meta["source"]["files"]) == set(RAW_FILES)

    passages = read_jsonl(tmp_path / PASSAGES_FILE)
    queries = read_jsonl(tmp_path / QUERIES_FILE)
    qrels = read_jsonl(tmp_path / QRELS_FILE)
    assert [int(row["passage_id"]) for row in passages] == sorted(
        int(row["passage_id"]) for row in passages
    )
    assert [int(row["query_id"]) for row in queries] == sorted(
        int(row["query_id"]) for row in queries
    )
    assert {row["query_id"] for row in qrels} <= {"5", "20", "30"}

    positives = {
        (row["query_id"], row["passage_id"])
        for row in qrels
        if row["rel"] == 1
    }
    negatives = {
        (row["query_id"], row["passage_id"])
        for row in qrels
        if row["rel"] == 0
    }
    assert positives == {("5", "1"), ("5", "2"), ("20", "5"), ("30", "7")}
    assert negatives == {("5", "3"), ("5", "4"), ("20", "6"), ("30", "8")}
    assert not positives & negatives
    assert all(row["rel"] in (0, 1) for row in qrels)


def test_load_roundtrip(tmp_path: Path) -> None:
    result = build_small()
    write_subset(
        tmp_path,
        paragraphs=small_paragraphs(),
        result=result,
        raw_files_sha256=RAW_FILES,
        target_queries=3,
        target_passages=14,
    )
    loaded = load_subset(tmp_path)
    assert loaded.subset_sha256 == result.subset_sha256
    assert len(loaded.passages) == 14
    assert len(loaded.queries) == 3
    assert len(loaded.qrels) == 8


def test_load_rejects_corrupted_subset_sha256(tmp_path: Path) -> None:
    result = build_small()
    write_subset(
        tmp_path,
        paragraphs=small_paragraphs(),
        result=result,
        raw_files_sha256=RAW_FILES,
        target_queries=3,
        target_passages=14,
    )
    meta_path = tmp_path / META_FILE
    meta = read_json(meta_path)
    meta["hash"]["subset_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(EvalDataError, match="subset_sha256"):
        load_subset(tmp_path)


def test_load_rejects_corrupted_file_bytes(tmp_path: Path) -> None:
    result = build_small()
    write_subset(
        tmp_path,
        paragraphs=small_paragraphs(),
        result=result,
        raw_files_sha256=RAW_FILES,
        target_queries=3,
        target_passages=14,
    )
    passages_path = tmp_path / PASSAGES_FILE
    passages_path.write_bytes(passages_path.read_bytes() + b"\n")
    with pytest.raises(EvalDataError, match="sha256 mismatch"):
        load_subset(tmp_path)


# --- целевые 5000/200 ------------------------------------------------------


def _big_fixture() -> tuple[list[dict], list[dict]]:
    paragraphs = [_paragraph(uid) for uid in range(5200)]
    questions = [
        _question(
            1000 + index,
            f"Вопрос номер {index} про сущность?",
            [index],
            [index, 2000 + index],
        )
        for index in range(200)
    ]
    return paragraphs, questions


def test_target_sizes_5000_passages_200_queries() -> None:
    paragraphs, questions = _big_fixture()
    result = build_subset(paragraphs, questions, target_queries=200, target_passages=5000)
    passages = set(result.gold) | set(result.hard_negatives) | set(result.fillers)
    assert len(passages) == 5000
    assert len(result.questions) == 200
    assert len(result.gold) == 200
    assert len(result.hard_negatives) == 200
    assert len(result.fillers) == 4600
    assert len(result.qrels) == 200
    assert all(int(passage_id) in passages for _, passage_id, rel in result.qrels if rel == 1)
    assert len({question["uid"] for question in result.questions}) == 200


# --- CLI -------------------------------------------------------------------


def _write_raw(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "RuBQ_2.0_paragraphs.json").write_text(
        json.dumps(small_paragraphs(), ensure_ascii=False), encoding="utf-8"
    )
    (raw / "RuBQ_2.0_dev.json").write_text(
        json.dumps(small_questions(), ensure_ascii=False), encoding="utf-8"
    )


def test_cli_subset_and_check(tmp_path: Path) -> None:
    from eval.cli import main

    raw = tmp_path / "raw"
    out = tmp_path / "out"
    _write_raw(raw)
    assert (
        main(
            [
                "rubq",
                "subset",
                "--raw",
                str(raw),
                "--out",
                str(out),
                "--queries",
                "3",
                "--passages",
                "14",
            ]
        )
        == 0
    )
    assert main(["rubq", "check", "--dir", str(out)]) == 0
    meta = read_json(out / META_FILE)
    assert meta["hash"]["subset_sha256"] == build_small().subset_sha256


def test_cli_subset_returns_failure_on_shortfall(tmp_path: Path) -> None:
    from eval.cli import main

    raw = tmp_path / "raw"
    out = tmp_path / "out"
    _write_raw(raw)
    assert (
        main(
            [
                "rubq",
                "subset",
                "--raw",
                str(raw),
                "--out",
                str(out),
                "--queries",
                "3",
                "--passages",
                "15",
            ]
        )
        == 2
    )

