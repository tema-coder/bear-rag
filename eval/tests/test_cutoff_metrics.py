"""E6-T2: срезы выдачи — retrieval ``@20`` и реранк ``10/5/3``.

Проверки offline, без поиска и без сети: метрики считаются из
ручных фикстур (``per_query.jsonl``/``rerank.json``), эталонные числа
выведены формулами ТЗ §2 и сверяются до ``1e-9``.
"""

from __future__ import annotations

import json
from math import log2
from pathlib import Path
from typing import Any

import pytest

from eval.errors import EvalConfigError, EvalDataError
from eval.harness.cutoffs import (
    apply_rerank_cutoffs,
    apply_retrieval_cutoffs,
    parse_ks,
    rerank_cutoff_payload,
    retrieval_cutoff_payload,
)
from eval.harness.parents import ParentIndex
from eval.io.jsonl import write_json, write_jsonl
from eval.metrics import CorpusChunk

_DEC = 1e-9
_DOC = "doc-1"

# Документ: секция h_1 (c1, c2) и секция h_2 (c3, c4).
_CHUNKS = (
    CorpusChunk("c1", _DOC, "alpha", parent_id="h_1", chunk_order=0, sequence=0),
    CorpusChunk(
        "c2", _DOC, "beta answer", parent_id="h_1", chunk_order=1, sequence=1
    ),
    CorpusChunk("c3", _DOC, "gamma", parent_id="h_2", chunk_order=0, sequence=2),
    CorpusChunk("c4", _DOC, "delta", parent_id="h_2", chunk_order=1, sequence=3),
)

#: ``N_rel`` для эталона ``h_1`` — два чанка (c1, c2).
_RANKING = (("c3", "h_2"), ("c1", "h_1"), ("c2", "h_1"))


def _index() -> ParentIndex:
    return ParentIndex.from_chunks(_CHUNKS)


def _hit(chunk_id: str, parent_id: str, rank: int) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "document_id": _DOC,
        "parent_id": parent_id,
        "rank": rank,
    }


def _hits(ranking=_RANKING) -> list[dict[str, Any]]:
    return [
        _hit(chunk_id, parent_id, rank)
        for rank, (chunk_id, parent_id) in enumerate(ranking, start=1)
    ]


def _row(
    hits: list[dict[str, Any]],
    *,
    question_id: str = "q1",
    mode: str = "hybrid",
) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "document_id": _DOC,
        "question_type": "text",
        "parent_ids": ["h_1"],
        "answer_span": "answer",
        "mode": mode,
        "hits": hits,
        "timings": {"total_ms": 1.0},
        "error": None,
    }


def _ndcg(relevant_ranks: list[int], k: int, n_rel: int) -> float:
    """nDCG@k с бинарной релевантностью (ТЗ §2), ручная формула."""
    dcg = sum(1.0 / log2(rank + 1) for rank in relevant_ranks if rank <= k)
    idcg = sum(1.0 / log2(position + 1) for position in range(1, min(k, n_rel) + 1))
    return dcg / idcg if idcg else 0.0


def _payload(rows: list[dict[str, Any]], ks: tuple[int, ...]) -> dict[str, Any]:
    run = {"modes": ["hybrid"], "chunker": "recursive"}
    return retrieval_cutoff_payload(run, rows, _index(), ks=ks)


# --- parse_ks ------------------------------------------------------------ #


def test_parse_ks_keeps_order_and_dedupes() -> None:
    assert parse_ks("10,5,3") == (10, 5, 3)
    assert parse_ks("5,5,3") == (5, 3)
    assert parse_ks([20]) == (20,)


@pytest.mark.parametrize("value", ["", "0", "-1", "a,b", []])
def test_parse_ks_rejects_bad_values(value: Any) -> None:
    with pytest.raises(EvalConfigError):
        parse_ks(value)


# --- retrieval: ручные значения @3/@5/@10 -------------------------------- #


def test_retrieval_metrics_at_3_5_10_match_manual_formula() -> None:
    metrics = _payload([_row(_hits())], ks=(3, 5, 10))["modes"]["hybrid"]
    retrieval = metrics["retrieval"]
    parent = metrics["parent"]

    # Релевантны ранги 2 и 3; в top-k denominator precision = min(k, 3).
    assert retrieval["recall@3"] == pytest.approx(1.0, abs=_DEC)
    assert retrieval["recall@5"] == pytest.approx(1.0, abs=_DEC)
    assert retrieval["recall@10"] == pytest.approx(1.0, abs=_DEC)
    assert retrieval["precision@3"] == pytest.approx(2.0 / 3.0, abs=_DEC)
    assert retrieval["precision@5"] == pytest.approx(2.0 / 3.0, abs=_DEC)
    assert retrieval["precision@10"] == pytest.approx(2.0 / 3.0, abs=_DEC)
    assert retrieval["mrr@3"] == pytest.approx(1.0 / 2.0, abs=_DEC)
    assert retrieval["mrr@5"] == pytest.approx(1.0 / 2.0, abs=_DEC)
    assert retrieval["mrr@10"] == pytest.approx(1.0 / 2.0, abs=_DEC)
    # N_rel = 2 (c1, c2), поэтому IDCG одинаков для всех срезов k >= 2.
    expected_ndcg = _ndcg([2, 3], 3, 2)
    assert retrieval["ndcg@3"] == pytest.approx(expected_ndcg, abs=_DEC)
    assert retrieval["ndcg@5"] == pytest.approx(expected_ndcg, abs=_DEC)
    assert retrieval["ndcg@10"] == pytest.approx(expected_ndcg, abs=_DEC)
    # Родитель h_1 извлечён (c1, c2), answer_span «answer» в его тексте.
    assert parent["parent_recall@3"] == pytest.approx(1.0, abs=_DEC)
    assert parent["answer_containment@3"] == pytest.approx(1.0, abs=_DEC)
    assert parent["parent_recall@10"] == pytest.approx(1.0, abs=_DEC)


def test_k_greater_than_hits_uses_min_denominator() -> None:
    short = [_row(_hits(_RANKING[:1]))]  # один хит: релевантность 0
    metrics = _payload(short, ks=(5, 10))["modes"]["hybrid"]["retrieval"]
    assert metrics["recall@5"] == 0.0
    assert metrics["precision@5"] == 0.0
    assert metrics["ndcg@5"] == 0.0

    two_hits = [_row(_hits(_RANKING[:2]))]  # релевантен только ранг 2
    metrics = _payload(two_hits, ks=(5, 10))["modes"]["hybrid"]["retrieval"]
    # precision: 1 релевантный / min(k, len(hits))=2.
    assert metrics["precision@5"] == pytest.approx(0.5, abs=_DEC)
    assert metrics["precision@10"] == pytest.approx(0.5, abs=_DEC)
    assert metrics["ndcg@5"] == pytest.approx(_ndcg([2], 5, 2), abs=_DEC)
    assert metrics["ndcg@10"] == pytest.approx(_ndcg([2], 10, 2), abs=_DEC)


def test_empty_output_gives_zeros() -> None:
    metrics = _payload([_row([])], ks=(20,))["modes"]["hybrid"]
    retrieval = metrics["retrieval"]
    parent = metrics["parent"]
    for name in ("recall@20", "precision@20", "ndcg@20", "mrr@20"):
        assert retrieval[name] == 0.0
    assert parent["parent_recall@20"] == 0.0
    assert parent["answer_containment@20"] == 0.0


def test_missing_question_ids_do_not_break_metrics() -> None:
    # Строка с ошибкой запроса: пустая выдача не выпадает из среднего.
    failed = _row([], question_id="q2")
    payload = retrieval_cutoff_payload(
        {"modes": ["hybrid"]}, [_row(_hits()), failed], _index(), ks=(20,)
    )["modes"]["hybrid"]
    assert payload["questions"] == 2
    assert payload["retrieval"]["recall@20"] == pytest.approx(0.5, abs=_DEC)


# --- реранк: 27 точек на фикстуре 3 кандидата × 3 среза × 3 повтора ------- #


def _rerank_fixture() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for candidate in (20, 30, 50):
        for repeat in (1, 2, 3):
            records.append(
                {
                    **_row(_hits()),
                    "candidate": candidate,
                    "repeat": repeat,
                }
            )
    return {
        "run_id": "run-fixture",
        "candidates": [20, 30, 50],
        "questions": ["q1"],
        "records": records,
    }


def test_rerank_cutoffs_27_points_with_manual_numbers() -> None:
    payload = rerank_cutoff_payload(
        _rerank_fixture(), _index().corpus, ks=(10, 5, 3)
    )
    assert len(payload["points"]) == 27
    assert len(payload["by_candidate_k"]) == 9
    expected_ndcg = _ndcg([2, 3], 10, 2)
    for point in payload["points"]:
        assert point["questions"] == 1
        assert point["ndcg"] == pytest.approx(expected_ndcg, abs=_DEC)
        assert point["recall"] == pytest.approx(1.0, abs=_DEC)
        assert point["mrr"] == pytest.approx(0.5, abs=_DEC)
        # precision@k = 2 / min(k, 3): при k=3 → 2/3, при 5/10 → 2/3 (3 хита).
        assert point["precision"] == pytest.approx(2.0 / 3.0, abs=_DEC)
    for aggregate in payload["by_candidate_k"]:
        assert aggregate["repeats"] == 3
        assert aggregate["points"] == 3
        assert aggregate["ndcg"] == pytest.approx(expected_ndcg, abs=_DEC)


def test_rerank_k_above_len_hits_is_same_as_full_output() -> None:
    payload = rerank_cutoff_payload(
        _rerank_fixture(), _index().corpus, ks=(10,)
    )
    point = payload["points"][0]
    # В фикстуре 3 хита: k=10 не добивает нулями знаменатель.
    assert point["precision"] == pytest.approx(2.0 / 3.0, abs=_DEC)
    assert point["ndcg"] == pytest.approx(_ndcg([2, 3], 10, 2), abs=_DEC)


# --- артефакты: запись, идемпотентность, сохранность источников ----------- #


def _write_chunks_artifact(datasets: Path, chunker: str = "recursive") -> None:
    chunks_dir = datasets / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        chunks_dir / f"{_DOC}.{chunker}.json",
        {
            "document_id": _DOC,
            "chunker": chunker,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "text": chunk.text,
                    "chunk_order": chunk.chunk_order,
                    "sequence": chunk.sequence,
                }
                for chunk in _CHUNKS
            ],
        },
    )


def test_apply_rerank_cutoffs_writes_artifacts_and_keeps_sources(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    datasets = tmp_path / "datasets"
    _write_chunks_artifact(datasets)
    rerank = _rerank_fixture()
    write_json(
        run_dir / "run.json",
        {"run_id": "run-fixture", "chunker": "recursive", "rerank": {}},
    )
    write_json(run_dir / "rerank.json", rerank)
    source_before = (run_dir / "rerank.json").read_bytes()

    first = apply_rerank_cutoffs(run_dir, datasets_dir=datasets)
    artifacts = {
        name: (run_dir / name).read_bytes()
        for name in ("rerank_cutoffs.json", "rerank_cutoffs.csv", "run.json")
    }
    second = apply_rerank_cutoffs(run_dir, datasets_dir=datasets)

    assert (run_dir / "rerank.json").read_bytes() == source_before
    assert first["points"] == second["points"]
    assert artifacts["rerank_cutoffs.json"] == (
        run_dir / "rerank_cutoffs.json"
    ).read_bytes()
    assert artifacts["rerank_cutoffs.csv"] == (
        run_dir / "rerank_cutoffs.csv"
    ).read_bytes()
    written = json.loads((run_dir / "rerank_cutoffs.json").read_text())
    assert len(written["points"]) == 27
    assert written["top_k"] == [10, 5, 3]
    assert "rerank_ms" in written["note"]
    updated = json.loads((run_dir / "run.json").read_text())
    assert updated["rerank"]["cutoffs"] == [10, 5, 3]
    assert len(updated["rerank"]["by_cutoff"]) == 9
    csv_lines = (run_dir / "rerank_cutoffs.csv").read_text().strip().splitlines()
    assert len(csv_lines) == 1 + 27


def test_apply_retrieval_cutoffs_appends_rows_once_and_keeps_sources(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    datasets = tmp_path / "datasets"
    _write_chunks_artifact(datasets)
    run = {
        "run_id": "run-fixture",
        "chunker": "recursive",
        "modes": ["hybrid"],
        "metrics": {
            "retrieval": {
                "hybrid": {
                    "overall": {
                        "recall@10": 0.0,
                        "ndcg@10": 0.0,
                        "mrr@10": 0.0,
                        "precision@10": 0.0,
                        "questions": 1,
                    }
                }
            },
            "parent": {
                "hybrid": {
                    "overall": {
                        "parent_recall@10": 0.0,
                        "answer_containment@10": 0.0,
                        "questions": 1,
                    }
                }
            },
        },
    }
    write_json(run_dir / "run.json", run)
    write_jsonl(run_dir / "per_query.jsonl", [_row(_hits())])
    (run_dir / "metrics.csv").write_text(
        "mode,scope,metric,k,value,n\n"
        "hybrid,overall,recall,20,1.0,1\n"
        "hybrid,overall,recall,10,1.0,1\n",
        encoding="utf-8",
    )
    source_before = (run_dir / "per_query.jsonl").read_bytes()

    first = apply_retrieval_cutoffs(run_dir, datasets_dir=datasets, ks=(20,))
    metrics_after_first = (run_dir / "metrics.csv").read_text()
    second = apply_retrieval_cutoffs(run_dir, datasets_dir=datasets, ks=(20,))

    assert (run_dir / "per_query.jsonl").read_bytes() == source_before
    assert first["metrics_csv_rows_added"] == 5  # ndcg, mrr, precision, parent, AC
    assert second["metrics_csv_rows_added"] == 0
    assert (run_dir / "metrics.csv").read_text() == metrics_after_first
    # Старые строки не потеряны: файл начинается с исходного префикса.
    assert metrics_after_first.startswith(
        "mode,scope,metric,k,value,n\n"
        "hybrid,overall,recall,20,1.0,1\n"
        "hybrid,overall,recall,10,1.0,1\n"
    )
    keys = [
        tuple(line.split(",")[:4])
        for line in metrics_after_first.strip().splitlines()[1:]
    ]
    assert len(keys) == len(set(keys))  # без дубликатов

    updated = json.loads((run_dir / "run.json").read_text())
    retrieval = updated["metrics"]["retrieval"]["hybrid"]["overall"]
    parent = updated["metrics"]["parent"]["hybrid"]["overall"]
    assert retrieval["recall@20"] == pytest.approx(1.0, abs=_DEC)
    assert retrieval["precision@20"] == pytest.approx(2.0 / 3.0, abs=_DEC)
    assert retrieval["ndcg@20"] == pytest.approx(_ndcg([2, 3], 20, 2), abs=_DEC)
    assert retrieval["mrr@20"] == pytest.approx(0.5, abs=_DEC)
    # Старые ключи сохраняются как были (не пересчитываются).
    assert retrieval["recall@10"] == 0.0
    assert parent["parent_recall@20"] == pytest.approx(1.0, abs=_DEC)
    assert parent["answer_containment@20"] == pytest.approx(1.0, abs=_DEC)


def test_apply_retrieval_cutoffs_rejects_run_without_chunker(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_json(run_dir / "run.json", {"run_id": "x"})
    write_jsonl(run_dir / "per_query.jsonl", [])
    with pytest.raises(EvalDataError):
        apply_retrieval_cutoffs(run_dir, datasets_dir=tmp_path, ks=(20,))
