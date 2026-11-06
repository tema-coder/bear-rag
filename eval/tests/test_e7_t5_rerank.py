"""E7-T5: реранк победителей MILCO — набор вопросов и срезы ``k``.

Проверки offline, без поиска, весов и сети:

* набор 20 ``question_id`` для реранка детерминированно совпадает с набором
  прошлого эксперимента E4-T3 (тот же ``seed=42``, ``n=20``, тот же
  ``labels.jsonl``) — иначе сравнение «до/после» некорректно;
* метрики срезов ``k=10/5/3`` на ручном ранжировании сверяются с формулами
  ТЗ §2 до ``1e-9`` (nDCG с ``IDCG`` по ``min(k, N_rel)``, Recall — бинарный
  «есть ли релевантный хит в top-k»).
"""

from __future__ import annotations

from math import log2
from pathlib import Path
from typing import Any

import pytest

from eval.config import EvalConfig
from eval.harness.cutoffs import rerank_cutoff_payload
from eval.harness.rerank import select_rerank_questions
from eval.metrics import CorpusChunk, CorpusIndex

_DEC = 1e-9
_DOC = "doc-1"

#: Набор реранка E4-T3 (``20261104T053916Z-535e18db``): 20 вопросов.
E4T3_QUESTION_IDS: tuple[str, ...] = (
    "q_2806304d_07",
    "q_537b1ca3_08",
    "q_5ae0d8f3_05",
    "q_5b77a87c_02",
    "q_5b77a87c_04",
    "q_5b77a87c_06",
    "q_80ae1592_04",
    "q_80ae1592_05",
    "q_8baa7f90_04",
    "q_8baa7f90_07",
    "q_90d95ab0_03",
    "q_90d95ab0_04",
    "q_90d95ab0_05",
    "q_941a5ae6_01",
    "q_941a5ae6_04",
    "q_a8c9144d_04",
    "q_c5b19d07_04",
    "q_c5b19d07_05",
    "q_ca3df2b6_05",
    "q_fdb911d1_03",
)

#: Локальные эталоны gitignored (``eval/datasets/local/labels.jsonl``).
_LOCAL_LABELS = (
    Path(__file__).resolve().parents[1] / "datasets" / "local" / "labels.jsonl"
)

# Документ: секция h_1 (c1, c2 — оба релевантны), секция h_2 (c3).
_CHUNKS = (
    CorpusChunk("c1", _DOC, "alpha", parent_id="h_1", chunk_order=0, sequence=0),
    CorpusChunk(
        "c2", _DOC, "beta answer", parent_id="h_1", chunk_order=1, sequence=1
    ),
    CorpusChunk("c3", _DOC, "gamma", parent_id="h_2", chunk_order=0, sequence=2),
)

#: Ранжирование реранкера: нерелевантный c3 выше двух релевантных.
_RANKING = (("c3", "h_2"), ("c1", "h_1"), ("c2", "h_1"))


def _corpus() -> CorpusIndex:
    return CorpusIndex.from_chunks(_CHUNKS)


def _rerank_payload() -> dict[str, Any]:
    """``rerank.json``-подобный payload с одним вопросом и одним повтором."""
    hits = [
        {
            "chunk_id": chunk_id,
            "document_id": _DOC,
            "parent_id": parent_id,
            "rank": rank,
        }
        for rank, (chunk_id, parent_id) in enumerate(_RANKING, start=1)
    ]
    return {
        "run_id": "test-e7t5",
        "chunker": "recursive",
        "candidates": [20],
        "questions": ["q1"],
        "records": [
            {
                "candidate": 20,
                "repeat": 1,
                "question_id": "q1",
                "document_id": _DOC,
                "question_type": "text",
                "parent_ids": ["h_1"],
                "answer_span": "answer",
                "hits": hits,
            }
        ],
    }


def test_question_ids_match_e4t3() -> None:
    """Тот же ``seed``/``n``/``labels.jsonl`` → те же 20 вопросов, что в E4-T3."""
    if not _LOCAL_LABELS.is_file():  # gitignored датасет: пропускаем вне стенда
        pytest.skip(f"local labels are absent: {_LOCAL_LABELS}")

    from eval.harness.retrieval import load_queries

    config = EvalConfig()
    selected = select_rerank_questions(
        load_queries(config), n=20, seed=int(config.seed)
    )
    assert selected == E4T3_QUESTION_IDS


def test_manual_ranking_cutoffs_to_1e_9() -> None:
    """nDCG/Recall срезов 10/5/3 на ручном ранжировании — до ``1e-9``."""
    payload = rerank_cutoff_payload(_rerank_payload(), _corpus(), ks=(10, 5, 3))
    by_k = {
        row["k"]: row
        for row in payload["by_candidate_k"]
        if row["candidate"] == 20
    }

    # N_rel = 2 (c1, c2 в секции h_1); IDCG@k — по min(k, N_rel).
    ideal_1 = 1.0
    ideal_2 = ideal_1 + 1.0 / log2(3)
    ideal_3 = ideal_2

    # Ранжирование [c3, c1, c2]: релевантные на позициях 2 и 3.
    dcg_10 = 1.0 / log2(3) + 1.0 / log2(4)
    expected = {
        10: {"ndcg": dcg_10 / ideal_2, "recall": 1.0},
        5: {"ndcg": dcg_10 / ideal_2, "recall": 1.0},
        3: {"ndcg": dcg_10 / ideal_3, "recall": 1.0},
    }
    for k, values in expected.items():
        assert by_k[k]["questions"] == 1
        assert abs(float(by_k[k]["ndcg"]) - values["ndcg"]) < _DEC
        assert abs(float(by_k[k]["recall"]) - values["recall"]) < _DEC


def test_milco_sparse_provenance_matches_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Поля ``sparse_model/revision/device`` MILCO-прогона непустые и из ENV."""
    from eval.sparse_milco import MilcoSparseEncoder

    model = "milco_300m"
    revision = "local-f2dcb75387b6"
    monkeypatch.setenv("SPARSE_MODEL_NAME", model)
    monkeypatch.setenv("SPARSE_REVISION", revision)
    monkeypatch.setenv("MILCO_DEVICE", "cpu")

    adapter = MilcoSparseEncoder(model)  # веса не загружаются: только метаданные
    info = adapter.info()

    assert adapter.loaded is False
    assert info.model_name == model
    assert info.revision == revision
    assert info.device == "cpu"
