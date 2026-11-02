"""Тесты retrieval-метрик (REQ-8, AC-4) — чистые функции, офлайн.

Фикстура AC-4: один документ ``d1``, 5 чанков, две эталонные секции
``h_1`` (``c1``–``c3``) и ``h_2`` (``c4``–``c5``), 3 запроса:

* ``q1`` → ``h_1`` (``N_rel = 3``), выдача ``[c4, c5, c1, c2, c3]``;
* ``q2`` → ``h_2`` (``N_rel = 2``), выдача ``[c1, c2, c4, c5, c3]``;
* ``q3`` → ``h_1 + h_2`` (``multi_section``, ``N_rel = 5``), все 5 хитов
  релевантны.

Ручной расчёт (``1/log2(2..6)`` = 1, 0.6309297535714575, 0.5,
0.43067655807339306, 0.38685280723454163):

===========  ==========  =============  =============  ===========
запрос       Recall@1   Precision@5    nDCG@5         MRR@10
===========  ==========  =============  =============  ===========
q1           0.0         3/5 = 0.6      1.3175293653 / 2.1309297536  1/3
q2           0.0         2/5 = 0.4      0.9306765581 / 1.6309297536  1/3
q3           1.0         5/5 = 1.0      1.0            1.0
macro        1/3         2/3 = 0.666…   0.7296434070   5/9 = 0.555…
===========  ==========  =============  =============  ===========

``nDCG@5(q1) = 0.6182885020492784``, ``nDCG@5(q2) = 0.5706417189553201``.
Перестановка релевантного ``c1`` с 3-го места на 1-е (``q1_perm``) даёт
``nDCG@5 = 0.8529278650606567`` и ``MRR@10 = 1.0`` — обе метрики растут.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from eval.errors import EvalDataError
from eval.metrics.models import (
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    GoldUnit,
    Hit,
    ordered_hits,
    top_k_hits,
    validate_k,
)
from eval.metrics.retrieval import (
    RetrievalMetrics,
    evaluate_retrieval,
    is_relevant,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

DOC = "d1"
H1 = GoldUnit(DOC, "h_1")
H2 = GoldUnit(DOC, "h_2")
DOC_UNIT = GoldUnit(DOC, None)

_DEC = 1e-9

#: Чанки корпуса AC-4: ``h_1`` — c1..c3, ``h_2`` — c4..c5.
_CORPUS: tuple[CorpusChunk, ...] = (
    CorpusChunk("c1", DOC, "alpha one", "h_1", chunk_order=0, sequence=0),
    CorpusChunk("c2", DOC, "alpha two", "h_1", chunk_order=1, sequence=1),
    CorpusChunk("c3", DOC, "alpha three", "h_1", chunk_order=2, sequence=2),
    CorpusChunk("c4", DOC, "beta one", "h_2", chunk_order=0, sequence=3),
    CorpusChunk("c5", DOC, "beta two", "h_2", chunk_order=1, sequence=4),
)

Q1 = GoldQuestion("q1", DOC, ("h_1",), "alpha one")
Q2 = GoldQuestion("q2", DOC, ("h_2",), "beta one")
Q3 = GoldQuestion("q3", DOC, ("h_1", "h_2"), "alpha one")
QUESTIONS = (Q1, Q2, Q3)


def _index() -> CorpusIndex:
    return CorpusIndex.from_chunks(_CORPUS)


def _hits(*chunks: tuple[str, str | None]) -> tuple[Hit, ...]:
    """Хиты в порядке выдачи: ``rank`` = 1..n, ``document_id`` = ``d1``."""
    return tuple(
        Hit(chunk_id, DOC, parent_id, rank)
        for rank, (chunk_id, parent_id) in enumerate(chunks, start=1)
    )


#: q1: релевантный ``c1`` только на 3-м месте.
Q1_HITS = _hits(
    ("c4", "h_2"), ("c5", "h_2"), ("c1", "h_1"), ("c2", "h_1"), ("c3", "h_1")
)
#: q2: первый релевантный ``c4`` на 3-м месте.
Q2_HITS = _hits(
    ("c1", "h_1"), ("c2", "h_1"), ("c4", "h_2"), ("c5", "h_2"), ("c3", "h_1")
)
#: q3: все пять хитов релевантны (multi_section).
Q3_HITS = _hits(
    ("c1", "h_1"), ("c2", "h_1"), ("c3", "h_1"), ("c4", "h_2"), ("c5", "h_2")
)
#: q1 после перестановки: ``c1`` с 3-го места на 1-е (обмен с ``c4``).
Q1_HITS_PERMUTED = _hits(
    ("c1", "h_1"), ("c5", "h_2"), ("c4", "h_2"), ("c2", "h_1"), ("c3", "h_1")
)

HITS_BY_QUESTION = {"q1": Q1_HITS, "q2": Q2_HITS, "q3": Q3_HITS}


# --- AC-4: поштучные метрики против ручного расчёта -----------------------


def test_ac4_recall_matches_manual() -> None:
    assert recall_at_k(Q1_HITS, Q1, 1) == 0.0
    assert recall_at_k(Q1_HITS, Q1, 5) == 1.0
    assert recall_at_k(Q2_HITS, Q2, 1) == 0.0
    assert recall_at_k(Q2_HITS, Q2, 5) == 1.0
    assert recall_at_k(Q3_HITS, Q3, 1) == 1.0
    assert recall_at_k(Q3_HITS, Q3, 5) == 1.0


def test_ac4_precision_matches_manual() -> None:
    assert precision_at_k(Q1_HITS, Q1, 5) == pytest.approx(0.6, abs=_DEC)
    assert precision_at_k(Q2_HITS, Q2, 5) == pytest.approx(0.4, abs=_DEC)
    assert precision_at_k(Q3_HITS, Q3, 5) == pytest.approx(1.0, abs=_DEC)
    # Precision@1: релевантен только первый хит q3.
    assert precision_at_k(Q1_HITS, Q1, 1) == 0.0
    assert precision_at_k(Q3_HITS, Q3, 1) == 1.0


def test_ac4_ndcg_matches_manual() -> None:
    index = _index()
    assert ndcg_at_k(Q1_HITS, Q1, 5, index) == pytest.approx(
        0.6182885020492784, abs=_DEC
    )
    assert ndcg_at_k(Q2_HITS, Q2, 5, index) == pytest.approx(
        0.5706417189553201, abs=_DEC
    )
    assert ndcg_at_k(Q3_HITS, Q3, 5, index) == pytest.approx(1.0, abs=_DEC)
    # k=10 при пяти хитах не меняет знаменатель IDCG (min(k, N_rel)).
    assert ndcg_at_k(Q1_HITS, Q1, 10, index) == pytest.approx(
        0.6182885020492784, abs=_DEC
    )
    assert ndcg_at_k(Q3_HITS, Q3, 10, index) == pytest.approx(1.0, abs=_DEC)


def test_ac4_mrr_matches_manual() -> None:
    assert mrr_at_k(Q1_HITS, Q1, 10) == pytest.approx(1.0 / 3.0, abs=_DEC)
    assert mrr_at_k(Q2_HITS, Q2, 10) == pytest.approx(1.0 / 3.0, abs=_DEC)
    assert mrr_at_k(Q3_HITS, Q3, 10) == pytest.approx(1.0, abs=_DEC)
    # Релевантный хит вне top-k не учитывается.
    assert mrr_at_k(Q2_HITS, Q2, 2) == 0.0


def test_ac4_permutation_increases_ndcg_and_mrr() -> None:
    index = _index()
    base_ndcg = ndcg_at_k(Q1_HITS, Q1, 5, index)
    permuted_ndcg = ndcg_at_k(Q1_HITS_PERMUTED, Q1, 5, index)
    base_mrr = mrr_at_k(Q1_HITS, Q1, 10)
    permuted_mrr = mrr_at_k(Q1_HITS_PERMUTED, Q1, 10)
    assert permuted_ndcg == pytest.approx(0.8529278650606567, abs=_DEC)
    assert permuted_ndcg > base_ndcg
    assert permuted_mrr == 1.0
    assert permuted_mrr > base_mrr
    assert recall_at_k(Q1_HITS_PERMUTED, Q1, 1) == 1.0


def test_ac4_macro_means() -> None:
    metrics = evaluate_retrieval(QUESTIONS, HITS_BY_QUESTION, _index())
    assert isinstance(metrics, RetrievalMetrics)
    assert metrics.questions == 3
    assert metrics.recall_at[1] == pytest.approx(1.0 / 3.0, abs=_DEC)
    assert metrics.recall_at[5] == pytest.approx(1.0, abs=_DEC)
    assert metrics.recall_at[10] == pytest.approx(1.0, abs=_DEC)
    assert metrics.recall_at[20] == pytest.approx(1.0, abs=_DEC)
    assert metrics.precision_at[5] == pytest.approx(2.0 / 3.0, abs=_DEC)
    assert metrics.ndcg_at[5] == pytest.approx(0.7296434070015329, abs=_DEC)
    # N_rel мал, поэтому nDCG@10 совпадает с nDCG@5.
    assert metrics.ndcg_at[10] == pytest.approx(0.7296434070015329, abs=_DEC)
    assert metrics.mrr_at_10 == pytest.approx(5.0 / 9.0, abs=_DEC)


# --- Разбивки и агрегация -------------------------------------------------


def test_evaluate_retrieval_breakdown_by_format_and_document() -> None:
    metrics = evaluate_retrieval(
        QUESTIONS,
        HITS_BY_QUESTION,
        _index(),
        ks=(1, 5),
        by_format={"q1": "pdf", "q2": "pdf", "q3": "docx", "unknown": "xlsx"},
        by_document={"q1": DOC, "q2": DOC, "q3": "other"},
    )
    assert set(metrics.by_format) == {"pdf", "docx"}
    assert metrics.by_format["pdf"]["recall@1"] == 0.0
    assert metrics.by_format["pdf"]["precision@5"] == pytest.approx(0.5, abs=_DEC)
    assert metrics.by_format["docx"]["recall@1"] == 1.0
    assert metrics.by_format["docx"]["ndcg@5"] == pytest.approx(1.0, abs=_DEC)
    assert metrics.by_document[DOC]["recall@1"] == 0.0
    assert metrics.by_document["other"]["recall@1"] == 1.0


def test_evaluate_retrieval_accepts_generator_hits() -> None:
    metrics = evaluate_retrieval(
        (Q1,), {"q1": (hit for hit in Q1_HITS)}, _index(), ks=(1, 5)
    )
    assert metrics.recall_at[1] == 0.0
    assert metrics.recall_at[5] == 1.0
    assert metrics.precision_at[5] == pytest.approx(0.6, abs=_DEC)


def test_flat_has_canonical_keys() -> None:
    metrics = evaluate_retrieval(QUESTIONS, HITS_BY_QUESTION, _index(), ks=(1, 5))
    flat = metrics.flat()
    assert set(flat) == {
        "recall@1",
        "recall@5",
        "precision@1",
        "precision@5",
        "ndcg@5",
        "ndcg@10",
        "mrr@10",
    }
    assert flat["mrr@10"] == pytest.approx(5.0 / 9.0, abs=_DEC)


def test_evaluate_retrieval_without_breakdowns_is_empty() -> None:
    metrics = evaluate_retrieval(QUESTIONS, HITS_BY_QUESTION, _index())
    assert dict(metrics.by_format) == {}
    assert dict(metrics.by_document) == {}


def test_missing_hits_for_question_count_as_empty_output() -> None:
    metrics = evaluate_retrieval((Q1,), {}, _index(), ks=(1, 5))
    assert metrics.questions == 1
    assert metrics.recall_at[5] == 0.0
    assert metrics.precision_at[5] == 0.0
    assert metrics.mrr_at_10 == 0.0
    assert metrics.ndcg_at[5] == 0.0


def test_no_questions_gives_zero_metrics() -> None:
    metrics = evaluate_retrieval((), {}, _index())
    assert metrics.questions == 0
    assert metrics.recall_at[1] == 0.0
    assert metrics.mrr_at_10 == 0.0
    assert metrics.ndcg_at[5] == 0.0


# --- Края: пустая и короткая выдача, N_rel = 0 ----------------------------


def test_precision_uses_min_k_and_len_hits() -> None:
    # 3 хита, релевантны второй и третий (c1, c3 из h_1).
    short = _hits(("c4", "h_2"), ("c1", "h_1"), ("c3", "h_1"))
    # Знаменатель min(5, 3) = 3, релевантны 2 из 3.
    assert precision_at_k(short, Q1, 5) == pytest.approx(2.0 / 3.0, abs=_DEC)
    # Знаменатель min(2, 3) = 2, релевантен только второй хит.
    assert precision_at_k(short, Q1, 2) == pytest.approx(0.5, abs=_DEC)


def test_empty_output_gives_zero_without_zero_division() -> None:
    assert precision_at_k((), Q1, 5) == 0.0
    assert recall_at_k((), Q1, 5) == 0.0
    assert mrr_at_k((), Q1, 10) == 0.0
    assert ndcg_at_k((), Q1, 5, _index()) == 0.0


def test_ndcg_zero_when_no_relevant_chunks_in_index() -> None:
    # В индексе нет чанков секции h_9: N_rel = 0, IDCG = 0.
    gold = GoldQuestion("q9", DOC, ("h_9",), "nothing")
    assert ndcg_at_k(Q1_HITS, gold, 5, _index()) == 0.0


def test_ndcg_k_larger_than_output_is_stable() -> None:
    index = _index()
    assert ndcg_at_k(Q1_HITS, Q1, 20, index) == ndcg_at_k(Q1_HITS, Q1, 5, index)


# --- N_rel согласован с is_relevant для документной единицы (M-2) ----------


def test_ndcg_document_gold_with_section_hits_is_one() -> None:
    """``(doc, None)`` покрывает и корневой, и секционный чанк: nDCG = 1.0.

    Регрессия: раньше ``N_rel((doc, None))`` считал все чанки документа, а
    ``is_relevant`` признавал только корневые, поэтому выдача из двух
    релевантных чанков давала ``nDCG ≈ 0.613`` вместо ``1.0``.
    """
    chunks = (
        CorpusChunk("c1", DOC, "root text", None, chunk_order=0, sequence=0),
        CorpusChunk("c2", DOC, "header text", "h_1", chunk_order=0, sequence=1),
    )
    index = CorpusIndex.from_chunks(chunks)
    gold = GoldQuestion("q", DOC, (None,), "root text")
    hits = (Hit("c1", DOC, None, 1), Hit("c2", DOC, "h_1", 2))
    assert index.n_relevant(gold.units) == 2
    assert is_relevant(hits[0], gold, index) is True
    assert is_relevant(hits[1], gold, index) is True
    assert ndcg_at_k(hits, gold, 5, index) == pytest.approx(1.0, abs=_DEC)


def test_ndcg_document_without_headers_is_correct() -> None:
    """Документ без заголовков: N_rel = числу чанков, nDCG по выдаче полный."""
    chunks = (
        CorpusChunk("r1", DOC, "root one", None, sequence=0),
        CorpusChunk("r2", DOC, "root two", None, sequence=1),
    )
    index = CorpusIndex.from_chunks(chunks)
    gold = GoldQuestion("q", DOC, (None,), "root one")
    hits = (Hit("r1", DOC, None, 1), Hit("r2", DOC, None, 2))
    assert index.n_relevant(gold.units) == 2
    assert ndcg_at_k(hits, gold, 5, index) == pytest.approx(1.0, abs=_DEC)


def test_n_relevant_matches_is_relevant_predicate() -> None:
    """Инвариант M-2: ``N_rel`` = число чанков, релевантных по ``is_relevant``."""
    index = _index()
    gold_questions = (
        *QUESTIONS,
        GoldQuestion("qd", DOC, (None,), "alpha one"),
        GoldQuestion("qmix", DOC, ("h_1", None), "alpha one"),
    )
    for gold in gold_questions:
        relevant = sum(
            1
            for chunk in _CORPUS
            if is_relevant(
                Hit(chunk.chunk_id, chunk.document_id, chunk.parent_id, 1),
                gold,
                index,
            )
        )
        assert index.n_relevant(gold.units) == relevant, gold.question_id


def test_n_relevant_rejects_non_units() -> None:
    with pytest.raises(TypeError):
        _index().n_relevant(("h_1",))  # type: ignore[arg-type]


# --- Модели, валидация, неизменяемость ------------------------------------


def test_is_relevant_uses_document_and_parent_only() -> None:
    index = _index()
    assert is_relevant(Hit("c1", DOC, "h_1", 1), Q1, index) is True
    assert is_relevant(Hit("c4", DOC, "h_2", 1), Q1, index) is False
    # Документная единица — весь документ: любой чанк документа релевантен.
    doc_gold = GoldQuestion("qd", DOC, (None,), "alpha one")
    assert is_relevant(Hit("c1", DOC, None, 1), doc_gold, index) is True
    assert is_relevant(Hit("c1", DOC, "h_1", 1), doc_gold, index) is True
    # Чужой документ по-прежнему не релевантен.
    assert is_relevant(Hit("c1", "other", None, 1), doc_gold, index) is False


def test_document_unit_n_rel_counts_all_chunks() -> None:
    index = _index()
    assert index.n_relevant((DOC_UNIT,)) == 5
    assert index.n_relevant((H1,)) == 3
    assert index.n_relevant((H1, H2)) == 5
    # Пересечение единиц не даёт двойного счёта: N_rel — различные чанки.
    assert index.n_relevant((DOC_UNIT, H1)) == 5
    # chunk_count — размер для сборки родителя, не N_rel.
    assert index.chunk_count(DOC_UNIT) == 5
    assert index.chunk_count(H1) == 3
    # Документная единица собирается по sequence: c1..c5.
    assert [chunk.chunk_id for chunk in index.chunks_of(DOC_UNIT)] == [
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
    ]


def test_section_chunks_are_ordered_by_chunk_order() -> None:
    chunks = (
        CorpusChunk("a", DOC, "third", "h_1", chunk_order=2, sequence=0),
        CorpusChunk("b", DOC, "first", "h_1", chunk_order=0, sequence=1),
        CorpusChunk("c", DOC, "second", "h_1", chunk_order=1, sequence=2),
    )
    index = CorpusIndex.from_chunks(chunks)
    assert [chunk.text for chunk in index.chunks_of(H1)] == [
        "first",
        "second",
        "third",
    ]


def test_rank_must_be_strictly_increasing() -> None:
    broken = (Hit("c1", DOC, "h_1", 2), Hit("c2", DOC, "h_1", 1))
    with pytest.raises(EvalDataError, match="increasing rank"):
        ordered_hits(broken)
    with pytest.raises(EvalDataError, match="increasing rank"):
        recall_at_k(broken, Q1, 5)
    with pytest.raises(EvalDataError, match="increasing rank"):
        precision_at_k(broken, Q1, 5)
    with pytest.raises(EvalDataError, match="increasing rank"):
        mrr_at_k(broken, Q1, 10)
    with pytest.raises(EvalDataError, match="increasing rank"):
        ndcg_at_k(broken, Q1, 5, _index())


def test_duplicate_rank_is_rejected() -> None:
    duplicates = (Hit("c1", DOC, "h_1", 1), Hit("c2", DOC, "h_1", 1))
    with pytest.raises(EvalDataError):
        ordered_hits(duplicates)


def test_hit_rank_is_one_based_positive() -> None:
    with pytest.raises(EvalDataError, match="1-based"):
        Hit("c1", DOC, "h_1", 0)
    with pytest.raises(TypeError):
        Hit("c1", DOC, "h_1", "1")  # type: ignore[arg-type]


def test_duplicate_question_id_raises() -> None:
    with pytest.raises(EvalDataError, match="duplicate question_id"):
        evaluate_retrieval((Q1, Q1), HITS_BY_QUESTION, _index())


def test_k_and_ks_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        validate_k(0)
    with pytest.raises(TypeError):
        validate_k(True)
    with pytest.raises(ValueError, match="ks must not be empty"):
        evaluate_retrieval(QUESTIONS, HITS_BY_QUESTION, _index(), ks=())
    with pytest.raises(ValueError, match="positive"):
        precision_at_k(Q1_HITS, Q1, 0)
    with pytest.raises(ValueError, match="positive"):
        top_k_hits(Q1_HITS, -1)


def test_top_k_hits_returns_prefix_and_keeps_input() -> None:
    hits = list(Q1_HITS)
    prefix = top_k_hits(hits, 2)
    assert [hit.chunk_id for hit in prefix] == ["c4", "c5"]
    assert hits == list(Q1_HITS)  # вход не изменён


def test_inputs_are_not_mutated_and_models_are_frozen() -> None:
    hits = list(Q1_HITS)
    metrics = evaluate_retrieval(
        list(QUESTIONS),
        {"q1": hits, "q2": list(Q2_HITS), "q3": list(Q3_HITS)},
        _index(),
    )
    assert hits == list(Q1_HITS)
    assert metrics.recall_at[1] == pytest.approx(1.0 / 3.0, abs=_DEC)
    with pytest.raises(FrozenInstanceError):
        metrics.mrr_at_10 = 0.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        metrics.recall_at[1] = 0.5  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        Q1.answer_span = "other"  # type: ignore[misc]


def test_gold_question_deduplicates_parent_units() -> None:
    gold = GoldQuestion("q", DOC, ("h_1", "h_1", ""), "alpha")
    assert gold.units == (GoldUnit(DOC, "h_1"), GoldUnit(DOC, None))


def test_corpus_index_from_payloads_and_duplicates() -> None:
    index = CorpusIndex.from_payloads(
        [
            {
                "chunk_id": "p1",
                "document_id": "doc",
                "text": "one",
                "parent_id": None,
                "sequence": 0,
            },
            {
                "chunk_id": "p2",
                "document_id": "doc",
                "text": "two",
                "parent_id": "h_1",
                "chunk_order": 0,
                "sequence": 1,
            },
        ]
    )
    assert index.unit_by_chunk["p1"] == GoldUnit("doc", None)
    assert index.unit_by_chunk["p2"] == GoldUnit("doc", "h_1")
    with pytest.raises(EvalDataError, match="duplicate chunk_id"):
        CorpusIndex.from_chunks(
            (
                CorpusChunk("p1", "doc", "one", None),
                CorpusChunk("p1", "doc", "two", None),
            )
        )


def test_corpus_index_payload_requires_keys() -> None:
    with pytest.raises(EvalDataError, match="missing required key"):
        CorpusChunk.from_payload({"chunk_id": "x", "document_id": "d"})
    with pytest.raises(EvalDataError, match="must be int"):
        CorpusChunk.from_payload(
            {"chunk_id": "x", "document_id": "d", "text": "t", "sequence": "0"}
        )


def test_wrong_types_are_rejected() -> None:
    index = _index()
    hit = Hit("c1", DOC, "h_1", 1)
    with pytest.raises(TypeError):
        is_relevant("c1", Q1, index)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        is_relevant(hit, "q1", index)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        is_relevant(hit, Q1, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        recall_at_k([hit, "c2"], Q1, 1)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        ndcg_at_k([hit], Q1, 1, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_retrieval([("q",)], {}, index)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        evaluate_retrieval((Q1,), [], index)  # type: ignore[arg-type]


# --- Валидация моделей (per-file coverage models.py ≥ 90%) -----------------


def test_gold_unit_validation_and_covers() -> None:
    with pytest.raises(TypeError):
        GoldUnit(1, None)  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        GoldUnit("   ", None)
    with pytest.raises(TypeError):
        GoldUnit(DOC, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GoldUnit(DOC, None).covers("h_1")  # type: ignore[arg-type]

    assert GoldUnit(DOC, "h_1").as_tuple() == (DOC, "h_1")
    assert GoldUnit(DOC, None).covers(GoldUnit(DOC, "h_1")) is True
    assert GoldUnit(DOC, "h_1").covers(GoldUnit(DOC, None)) is False
    assert GoldUnit(DOC, "h_1").covers(GoldUnit("other", "h_1")) is False
    assert GoldUnit(DOC, "h_1").covers(H1) is True


def test_gold_question_validation_branches() -> None:
    with pytest.raises(TypeError):
        GoldQuestion(1, DOC, ("h_1",), "span")  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        GoldQuestion("q", "   ", ("h_1",), "span")
    with pytest.raises(TypeError):
        GoldQuestion("q", DOC, "h_1", "span")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GoldQuestion("q", DOC, 42, "span")  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        GoldQuestion("q", DOC, (), "span")
    with pytest.raises(TypeError):
        GoldQuestion("q", DOC, ("h_1",), 1)  # type: ignore[arg-type]


def test_corpus_chunk_validation_branches() -> None:
    with pytest.raises(TypeError):
        CorpusChunk(1, DOC, "text", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CorpusChunk("c", DOC, 1, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CorpusChunk("c", DOC, "text", None, chunk_order="0")  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        CorpusChunk("c", DOC, "text", None, chunk_order=-1)
    with pytest.raises(TypeError):
        CorpusChunk("c", DOC, "text", None, sequence=True)  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        CorpusChunk("c", DOC, "text", None, sequence=-1)
    with pytest.raises(TypeError):
        CorpusChunk.from_payload([])  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        CorpusChunk.from_payload(
            {"chunk_id": "x", "document_id": DOC, "text": "t", "sequence": -1}
        )
    with pytest.raises(EvalDataError):
        CorpusChunk.from_payload(
            {"chunk_id": "x", "document_id": DOC, "text": "t", "chunk_order": -1}
        )


def test_corpus_index_validation_branches() -> None:
    with pytest.raises(TypeError):
        CorpusIndex(chunks_by_unit=[], unit_by_chunk={})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CorpusIndex(chunks_by_unit={}, unit_by_chunk=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CorpusIndex(chunks_by_unit={"x": ()}, unit_by_chunk={})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        CorpusIndex(chunks_by_unit={H1: 42}, unit_by_chunk={})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        CorpusIndex(
            chunks_by_unit={H1: ("x",)},  # type: ignore[dict-item]
            unit_by_chunk={"x": H1},
        )
    with pytest.raises(TypeError):
        CorpusIndex(
            chunks_by_unit={},
            unit_by_chunk={"c": "h_1"},  # type: ignore[dict-item]
        )
    # Документная единица не может содержать чанк другого документа.
    with pytest.raises(EvalDataError):
        CorpusIndex(
            chunks_by_unit={GoldUnit("a", None): (CorpusChunk("c", "b", "t"),)},
            unit_by_chunk={"c": GoldUnit("b", None)},
        )
    # Секционная единица не может содержать чанк другой секции.
    with pytest.raises(EvalDataError):
        CorpusIndex(
            chunks_by_unit={H1: (CorpusChunk("c", DOC, "t", "h_2"),)},
            unit_by_chunk={"c": GoldUnit(DOC, "h_2")},
        )
    # Инвариант согласованности карт: чанк должен быть в unit_by_chunk.
    with pytest.raises(EvalDataError):
        CorpusIndex(
            chunks_by_unit={H1: (CorpusChunk("c", DOC, "t", "h_1"),)},
            unit_by_chunk={},
        )
    with pytest.raises(EvalDataError):
        CorpusIndex(
            chunks_by_unit={H1: (CorpusChunk("c", DOC, "t", "h_1"),)},
            unit_by_chunk={"c": H2},
        )


def test_corpus_index_and_ordered_hits_validation() -> None:
    with pytest.raises(TypeError):
        CorpusIndex.from_chunks(("not a chunk",))  # type: ignore[arg-type]
    with pytest.raises(EvalDataError):
        CorpusIndex.from_chunks(
            (
                CorpusChunk("c", DOC, "one", None),
                CorpusChunk("c", DOC, "two", None),
            )
        )
    with pytest.raises(TypeError):
        ordered_hits("hits")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ordered_hits(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ordered_hits(["not a hit"])  # type: ignore[list-item]
