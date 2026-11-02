"""Тесты parent-метрик (REQ-9, AC-5) — чистые функции, офлайн.

AC-5: секция ``h_1`` документа ``docA`` состоит из 4 чанков
(``chunk_order`` 0…3), answer span «сорок два процента» лежит **в чанке 2**.
Хит указывает на чанк 2 → ``build_parent_text`` содержит все 4 чанка в
порядке 0,1,2,3, ``AnswerContainment@10 = 1.0``. Удаление чанка 2 из корпуса
(или подмена его текста) → ``0.0`` — метрика проверяет ответ в собранном
родителе, а не в выдаче.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from eval.errors import EvalDataError
from eval.metrics.models import CorpusChunk, CorpusIndex, GoldQuestion, GoldUnit, Hit
from eval.metrics.parent import (
    ParentMetrics,
    answer_containment_at_k,
    build_parent_text,
    evaluate_parent,
    parent_recall_at_k,
)

DOC = "docA"
H1 = GoldUnit(DOC, "h_1")
H2 = GoldUnit(DOC, "h_2")
DOC_UNIT = GoldUnit(DOC, None)
SPAN = "сорок два процента"

#: AC-5: 4 чанка секции h_1, ответ — в s2.
_SECTION_TEXTS: tuple[str, str, str, str] = (
    "Первое предложение раздела",
    "Второе предложение раздела",
    "Ответ сорок два процента",
    "Четвёртое предложение раздела",
)

#: Вторая секция того же документа — для multi_section и recall.
_OTHER_TEXTS: tuple[str, str] = (
    "Другой раздел начало",
    "Другой раздел конец",
)

_CORPUS: tuple[CorpusChunk, ...] = tuple(
    CorpusChunk(f"s{index}", DOC, text, "h_1", chunk_order=index, sequence=index)
    for index, text in enumerate(_SECTION_TEXTS)
) + tuple(
    CorpusChunk(
        f"o{index}", DOC, text, "h_2", chunk_order=index, sequence=4 + index
    )
    for index, text in enumerate(_OTHER_TEXTS)
)


def _index(chunks: tuple[CorpusChunk, ...] = _CORPUS) -> CorpusIndex:
    return CorpusIndex.from_chunks(chunks)


def _hit(chunk_id: str, parent_id: str | None = "h_1", rank: int = 1) -> Hit:
    return Hit(chunk_id, DOC, parent_id, rank)


def _parent_texts(index: CorpusIndex, hits: tuple[Hit, ...]) -> dict[GoldUnit, str]:
    return build_parent_text(hits, index.chunks_by_unit)


def _without(chunk_id: str) -> tuple[CorpusChunk, ...]:
    return tuple(chunk for chunk in _CORPUS if chunk.chunk_id != chunk_id)


# --- AC-5: сборка родителя и containment ----------------------------------


def test_ac5_parent_text_contains_all_four_chunks_in_order() -> None:
    index = _index()
    hits = (_hit("s2"),)
    texts = _parent_texts(index, hits)
    assert texts[H1] == "\n".join(_SECTION_TEXTS)
    # Порядок 0,1,2,3 сохранён, а не порядок выдачи.
    positions = [texts[H1].index(text) for text in _SECTION_TEXTS]
    assert positions == sorted(positions)


def test_ac5_answer_containment_is_one_when_chunk_two_retrieved() -> None:
    index = _index()
    hits = (_hit("s2"),)
    texts = _parent_texts(index, hits)
    gold = GoldQuestion("q_ac5", DOC, ("h_1",), SPAN)
    assert answer_containment_at_k(hits, gold, 10, texts) == 1.0
    assert parent_recall_at_k(hits, gold, 10) == 1.0


def test_ac5_removing_chunk_two_breaks_containment() -> None:
    broken_index = _index(_without("s2"))
    hits = (_hit("s2"),)
    texts = _parent_texts(broken_index, hits)
    gold = GoldQuestion("q_ac5", DOC, ("h_1",), SPAN)
    # Три оставшихся чанка на месте, но ответа в них нет.
    remaining = "\n".join((_SECTION_TEXTS[0], _SECTION_TEXTS[1], _SECTION_TEXTS[3]))
    assert texts[H1] == remaining
    assert SPAN not in texts[H1]
    assert answer_containment_at_k(hits, gold, 10, texts) == 0.0


def test_ac5_replacing_chunk_two_text_breaks_containment() -> None:
    replaced = tuple(
        CorpusChunk(
            chunk.chunk_id,
            chunk.document_id,
            "Бессмысленный текст" if chunk.chunk_id == "s2" else chunk.text,
            chunk.parent_id,
            chunk_order=chunk.chunk_order,
            sequence=chunk.sequence,
        )
        for chunk in _CORPUS
    )
    index = _index(replaced)
    hits = (_hit("s2"),)
    gold = GoldQuestion("q_ac5", DOC, ("h_1",), SPAN)
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 0.0


def test_containment_normalizes_case_and_yo() -> None:
    index = _index()
    hits = (_hit("s2"),)
    gold = GoldQuestion("q", DOC, ("h_1",), "СОРОК ДВА ПРОЦЕНТА")
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 1.0


# --- multi_section и пересечение условий ---------------------------------


def test_multi_section_parent_recall_half_when_one_of_two_found() -> None:
    index = _index()
    gold = GoldQuestion("qm", DOC, ("h_1", "h_2"), SPAN)
    hits = (_hit("s0"),)
    assert parent_recall_at_k(hits, gold, 10) == 0.5
    # Достаточно любого эталонного родителя с ответом.
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 1.0


def test_multi_section_containment_zero_when_found_parent_lacks_span() -> None:
    index = _index()
    gold = GoldQuestion("qm", DOC, ("h_1", "h_2"), SPAN)
    hits = (_hit("o0", "h_2"),)
    assert parent_recall_at_k(hits, gold, 10) == 0.5
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 0.0


def test_containment_is_intersection_not_conditional_probability() -> None:
    index = _index()
    gold = GoldQuestion("q", DOC, ("h_1",), SPAN)
    # Span есть в корпусе, но эталонный родитель не извлечён → 0.
    hits = (_hit("o0", "h_2"),)
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 0.0
    # Родитель извлечён, но span в переданном тексте отсутствует → 0.
    assert answer_containment_at_k(hits, gold, 10, {}) == 0.0
    # Пустой answer span не подтверждает ничего.
    empty = GoldQuestion("q0", DOC, ("h_1",), "")
    assert answer_containment_at_k((_hit("s0"),), empty, 10, {H1: "текст"}) == 0.0


def test_recall_respects_k_depth() -> None:
    index = _index()
    gold = GoldQuestion("qm", DOC, ("h_1", "h_2"), SPAN)
    hits = (_hit("s0", "h_1", 1), _hit("o0", "h_2", 2))
    assert parent_recall_at_k(hits, gold, 1) == 0.5
    assert parent_recall_at_k(hits, gold, 2) == 1.0
    assert parent_recall_at_k(hits, gold, 10) == 1.0
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 1.0


def test_extra_non_gold_parents_do_not_reduce_recall() -> None:
    index = _index()
    gold = GoldQuestion("q", DOC, ("h_1",), SPAN)
    hits = (_hit("o0", "h_2", 1), _hit("s0", "h_1", 2))
    assert parent_recall_at_k(hits, gold, 10) == 1.0
    assert answer_containment_at_k(hits, gold, 10, _parent_texts(index, hits)) == 1.0


# --- parent_id=None: документная единица ----------------------------------


def test_document_unit_is_built_by_sequence() -> None:
    doc = "docB"
    chunks = (
        CorpusChunk("late", doc, "третья часть", None, chunk_order=0, sequence=30),
        CorpusChunk("early", doc, "первая часть", None, chunk_order=0, sequence=10),
        CorpusChunk("mid", doc, "вторая часть", None, chunk_order=0, sequence=20),
    )
    index = CorpusIndex.from_chunks(chunks)
    unit = GoldUnit(doc, None)
    assert index.parent_text(unit) == "первая часть\nвторая часть\nтретья часть"
    hits = (Hit("mid", doc, None, 1),)
    texts = build_parent_text(hits, index.chunks_by_unit)
    assert texts[unit] == "первая часть\nвторая часть\nтретья часть"
    gold = GoldQuestion("qd", doc, (None,), "вторая часть")
    assert answer_containment_at_k(hits, gold, 10, texts) == 1.0


def test_document_unit_includes_chunks_with_headers() -> None:
    doc = "docC"
    chunks = (
        CorpusChunk("x1", doc, "заголовочный чанк", "h_1", chunk_order=0, sequence=0),
        CorpusChunk("x2", doc, "обычный чанк", None, chunk_order=0, sequence=1),
        CorpusChunk("x3", doc, "ответ в хвосте", "h_2", chunk_order=0, sequence=2),
    )
    index = CorpusIndex.from_chunks(chunks)
    unit = GoldUnit(doc, None)
    # «Весь документ» — все чанки по sequence, а не только parent_id=None.
    assert index.parent_text(unit) == (
        "заголовочный чанк\nобычный чанк\nответ в хвосте"
    )
    assert index.n_relevant((unit,)) == 3
    hits = (Hit("x2", doc, None, 1),)
    gold = GoldQuestion("qdoc", doc, (None,), "ответ в хвосте")
    assert answer_containment_at_k(
        hits, gold, 10, build_parent_text(hits, index.chunks_by_unit)
    ) == 1.0


# --- build_parent_text: форма результата ----------------------------------


def test_build_parent_text_deduplicates_units_and_returns_new_dict() -> None:
    index = _index()
    hits = (_hit("s0", rank=1), _hit("s1", rank=2), _hit("o0", "h_2", 3))
    texts = build_parent_text(hits, index.chunks_by_unit)
    assert set(texts) == {H1, H2}
    assert texts[H1] == "\n".join(_SECTION_TEXTS)
    assert texts[H2] == "\n".join(_OTHER_TEXTS)


def test_build_parent_text_empty_hits_and_missing_unit() -> None:
    index = _index()
    assert build_parent_text((), index.chunks_by_unit) == {}
    missing = (_hit("zz", "h_9"),)
    expected = {GoldUnit(DOC, "h_9"): ""}
    assert build_parent_text(missing, index.chunks_by_unit) == expected


def test_build_parent_text_does_not_mutate_mapping() -> None:
    index = _index()
    before = dict(index.chunks_by_unit)
    build_parent_text((_hit("s0"),), index.chunks_by_unit)
    assert dict(index.chunks_by_unit) == before


def test_build_parent_text_validates_arguments() -> None:
    index = _index()
    with pytest.raises(TypeError):
        build_parent_text((_hit("s0"),), [])
    with pytest.raises(TypeError):
        build_parent_text((_hit("s0"),), {H1: "text"})
    with pytest.raises(TypeError):
        build_parent_text((_hit("s0"),), {H1: ("text",)})
    with pytest.raises(EvalDataError):
        build_parent_text(
            (_hit("s0", rank=2), _hit("s1", rank=1)), index.chunks_by_unit
        )


# --- evaluate_parent: macro и разбивки ------------------------------------


Q1 = GoldQuestion("q1", DOC, ("h_1",), SPAN)
Q2 = GoldQuestion("q2", DOC, ("h_2",), SPAN)
Q3 = GoldQuestion("q3", DOC, ("h_1", "h_2"), SPAN)

HITS_BY_QUESTION = {
    "q1": (_hit("s0", "h_1", 1),),
    "q2": (_hit("s0", "h_1", 1),),
    "q3": (_hit("s0", "h_1", 1),),
}


def test_evaluate_parent_macro_means() -> None:
    index = _index()
    texts = index.parent_texts((H1, H2))
    metrics = evaluate_parent(
        (Q1, Q2, Q3), HITS_BY_QUESTION, index, texts, ks=(1, 5, 10)
    )
    assert isinstance(metrics, ParentMetrics)
    assert metrics.questions == 3
    for k in (1, 5, 10):
        assert metrics.parent_recall_at[k] == pytest.approx(0.5, abs=1e-9)
        assert metrics.answer_containment_at[k] == pytest.approx(2.0 / 3.0, abs=1e-9)
    assert metrics.flat()["parent_recall@10"] == pytest.approx(0.5, abs=1e-9)
    assert metrics.flat()["answer_containment@1"] == pytest.approx(
        2.0 / 3.0, abs=1e-9
    )


def test_evaluate_parent_breakdowns() -> None:
    index = _index()
    metrics = evaluate_parent(
        (Q1, Q2, Q3),
        HITS_BY_QUESTION,
        index,
        index.parent_texts((H1, H2)),
        ks=(10,),
        by_format={"q1": "pdf", "q2": "pdf", "q3": "docx", "ghost": "xlsx"},
        by_document={"q1": DOC, "q2": "other", "q3": DOC},
    )
    assert set(metrics.by_format) == {"pdf", "docx"}
    # pdf = q1 (recall 1) + q2 (recall 0) → 0.5; docx = q3 (0.5).
    assert metrics.by_format["pdf"]["parent_recall@10"] == pytest.approx(0.5)
    assert metrics.by_format["pdf"]["answer_containment@10"] == pytest.approx(0.5)
    assert metrics.by_format["docx"]["parent_recall@10"] == pytest.approx(0.5)
    assert metrics.by_document["other"]["answer_containment@10"] == 0.0
    assert metrics.by_document[DOC]["answer_containment@10"] == pytest.approx(1.0)


def test_evaluate_parent_accepts_generator_hits() -> None:
    index = _index()
    metrics = evaluate_parent(
        (Q1,), {"q1": (hit for hit in (_hit("s0"),))}, index, {}, ks=(10,)
    )
    assert metrics.parent_recall_at[10] == 1.0
    assert metrics.answer_containment_at[10] == 1.0


def test_evaluate_parent_falls_back_to_corpus_text() -> None:
    index = _index()
    metrics = evaluate_parent((Q1,), HITS_BY_QUESTION, index, {}, ks=(10,))
    assert metrics.parent_recall_at[10] == 1.0
    assert metrics.answer_containment_at[10] == 1.0


def test_evaluate_parent_missing_hits_are_empty_output() -> None:
    index = _index()
    metrics = evaluate_parent((Q1,), {}, index, {}, ks=(10,))
    assert metrics.questions == 1
    assert metrics.parent_recall_at[10] == 0.0
    assert metrics.answer_containment_at[10] == 0.0


def test_evaluate_parent_no_questions() -> None:
    index = _index()
    metrics = evaluate_parent((), {}, index, {}, ks=(10,))
    assert metrics.questions == 0
    assert metrics.parent_recall_at[10] == 0.0
    assert dict(metrics.by_format) == {}


# --- Валидация и неизменяемость -------------------------------------------


def test_parent_metrics_reject_broken_ranks() -> None:
    index = _index()
    gold = GoldQuestion("q", DOC, ("h_1",), SPAN)
    broken = (_hit("s0", rank=2), _hit("s1", rank=1))
    with pytest.raises(EvalDataError, match="increasing rank"):
        parent_recall_at_k(broken, gold, 10)
    with pytest.raises(EvalDataError, match="increasing rank"):
        answer_containment_at_k(broken, gold, 10, {H1: SPAN})
    with pytest.raises(EvalDataError, match="increasing rank"):
        evaluate_parent((gold,), {"q": broken}, index, {}, ks=(10,))


def test_parent_functions_validate_types_and_k() -> None:
    index = _index()
    gold = GoldQuestion("q", DOC, ("h_1",), SPAN)
    hit = _hit("s0")
    with pytest.raises(TypeError):
        parent_recall_at_k([hit], "gold", 10)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        answer_containment_at_k([hit], "gold", 10, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        answer_containment_at_k([hit], gold, 10, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parent_recall_at_k(["s0"], gold, 10)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="positive"):
        parent_recall_at_k([hit], gold, 0)
    with pytest.raises(ValueError, match="positive"):
        answer_containment_at_k([hit], gold, -1, {})
    with pytest.raises(ValueError, match="ks must not be empty"):
        evaluate_parent((gold,), {"q": (hit,)}, index, {}, ks=())
    with pytest.raises(TypeError):
        evaluate_parent((gold,), {"q": (hit,)}, {}, {}, ks=(10,))
    with pytest.raises(TypeError):
        evaluate_parent((gold,), [], index, {}, ks=(10,))
    with pytest.raises(TypeError):
        evaluate_parent((gold,), {"q": (hit,)}, index, [], ks=(10,))
    with pytest.raises(TypeError):
        evaluate_parent(("q",), {"q": (hit,)}, index, {}, ks=(10,))


def test_parent_duplicate_question_raises() -> None:
    index = _index()
    gold = GoldQuestion("q", DOC, ("h_1",), SPAN)
    with pytest.raises(EvalDataError, match="duplicate question_id"):
        evaluate_parent((gold, gold), {"q": (_hit("s0"),)}, index, {}, ks=(10,))


def test_parent_metrics_are_frozen_and_inputs_untouched() -> None:
    index = _index()
    texts = dict(index.parent_texts((H1, H2)))
    snapshot = dict(texts)
    hits = [_hit("s0")]
    metrics = evaluate_parent((Q1,), {"q1": hits}, index, texts, ks=(10,))
    assert hits == [_hit("s0")]
    assert texts == snapshot
    assert metrics.parent_recall_at[10] == 1.0
    with pytest.raises(FrozenInstanceError):
        metrics.questions = 0  # type: ignore[misc]
    with pytest.raises(TypeError):
        metrics.parent_recall_at[10] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        metrics.by_format["pdf"] = {}  # type: ignore[index]


def test_document_unit_gold_is_covered_by_section_hit() -> None:
    """Документная единица покрывает любой чанк документа (M-2).

    Единая семантика с ``is_relevant``/``N_rel``: хит секции ``h_1``
    удовлетворяет золоту «документ целиком», а не только чанк ``parent_id=None``.
    """
    index = _index()
    gold = GoldQuestion("q", DOC, (None,), SPAN)
    hits = (_hit("s0", "h_1"),)
    assert parent_recall_at_k(hits, gold, 10) == 1.0
    assert DOC_UNIT != H1
    texts = index.parent_texts((DOC_UNIT,))
    assert answer_containment_at_k(hits, gold, 10, texts) == 1.0


def test_parent_recall_zero_for_other_document_hit() -> None:
    """Хит другого документа не покрывает документную единицу."""
    index = _index()
    gold = GoldQuestion("q", DOC, (None,), SPAN)
    hits = (Hit("x", "other", "h_1", 1),)
    assert parent_recall_at_k(hits, gold, 10) == 0.0
    assert answer_containment_at_k(hits, gold, 10, index.parent_texts((DOC_UNIT,))) == 0.0
