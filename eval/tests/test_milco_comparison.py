"""E7-T3: сводная матрица MILCO — сверка метрик из ``per_query.jsonl``.

Тесты офлайн: собирают крошечные артефакты прогонов в ``tmp_path`` и
проверяют, что сводка пересчитывает метрики из журнала запросов (а не берёт
готовые числа из ``run.json``) и детерминирована.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.metrics import (
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    Hit,
    evaluate_parent,
    evaluate_retrieval,
)
from eval.report.comparison import (
    METRIC_KEYS,
    ConfigSpec,
    build_comparison,
    comparison_csv,
    comparison_json,
    latency_from_rows,
    metrics_from_rows,
    write_comparison,
)

RUN_ID = "20260101T000000Z-deadbeef"
SPARSE_RUN_ID = "20260101T000001Z-deadbeef"


def _corpus() -> CorpusIndex:
    chunks = (
        CorpusChunk(
            chunk_id="c1",
            document_id="d1",
            text="Здесь ответ на первый вопрос.",
            parent_id="h_1",
            chunk_order=0,
            sequence=0,
        ),
        CorpusChunk(
            chunk_id="c2",
            document_id="d1",
            text="Продолжение первой секции.",
            parent_id="h_1",
            chunk_order=1,
            sequence=1,
        ),
        CorpusChunk(
            chunk_id="c3",
            document_id="d1",
            text="ответ во второй секции.",
            parent_id="h_2",
            chunk_order=0,
            sequence=2,
        ),
    )
    return CorpusIndex.from_chunks(chunks)


def _row(
    question_id: str,
    parent_ids: list[str],
    hits: list[tuple[str, str, str]],
    *,
    mode: str,
    answer_span: str = "ответ",
    timings: dict[str, float] | None = None,
) -> dict:
    return {
        "question_id": question_id,
        "document_id": "d1",
        "question_type": "text",
        "parent_ids": parent_ids,
        "answer_span": answer_span,
        "mode": mode,
        "hits": [
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "parent_id": parent_id,
                "rank": rank,
                "score": 1.0 / rank,
            }
            for rank, (chunk_id, document_id, parent_id) in enumerate(
                hits, start=1
            )
        ],
        "timings": timings
        or {
            "embedding_ms": 10.0,
            "sparse_ms": 2.0,
            "search_ms": 3.0,
            "rerank_ms": 0.0,
            "total_ms": 15.0,
        },
        "error": None,
    }


def _rows(mode: str = "hybrid") -> tuple[dict, ...]:
    """Q1: релевантный хит на rank 2; Q2: релевантный хит на rank 1."""
    return (
        _row("q1", ["h_1"], [("c3", "d1", "h_2"), ("c1", "d1", "h_1")], mode=mode),
        _row("q2", ["h_2"], [("c3", "d1", "h_2")], mode=mode),
    )


def _write_run(
    root: Path,
    run_id: str,
    rows: tuple[dict, ...],
    *,
    not_prod_path: bool = False,
) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    run = {
        "run_id": run_id,
        "chunker": "recursive",
        "collection_name": "rag_eval_" + "a" * 64,
        "not_prod_path": not_prod_path,
    }
    (run_dir / "run.json").write_text(
        json.dumps(run), encoding="utf-8"
    )
    (run_dir / "per_query.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return run_dir


def test_metrics_recomputed_from_per_query() -> None:
    """Три значения сверяются с ручным расчётом по ``per_query.jsonl``."""
    metrics = metrics_from_rows(_rows(), mode="hybrid", corpus_index=_corpus())

    assert set(metrics) == set(METRIC_KEYS)
    assert metrics["recall@10"] == pytest.approx(1.0)
    assert metrics["mrr@20"] == pytest.approx(0.75)
    # Q1: релевантный хит на rank 2 при N_rel=2; Q2: rank 1 при N_rel=1.
    assert metrics["ndcg@5"] == pytest.approx(0.693426, abs=1e-6)
    assert metrics["parent_recall@10"] == pytest.approx(1.0)
    assert metrics["answer_containment@10"] == pytest.approx(1.0)


def test_metrics_match_canonical_functions() -> None:
    """Агрегатор не переписывает формулы: те же числа, что у E3/E6."""
    rows = _rows()
    questions = tuple(
        GoldQuestion(
            question_id=row["question_id"],
            document_id=row["document_id"],
            parent_ids=tuple(row["parent_ids"]),
            answer_span=row["answer_span"],
        )
        for row in rows
    )
    hits = {
        row["question_id"]: tuple(
            Hit(
                chunk_id=hit["chunk_id"],
                document_id=hit["document_id"],
                parent_id=hit["parent_id"],
                rank=hit["rank"],
            )
            for hit in row["hits"]
        )
        for row in rows
    }
    index = _corpus()
    expected = {
        **evaluate_retrieval(
            questions, hits, index, ndcg_ks=(5, 10, 20), mrr_ks=(10, 20)
        ).flat(),
        **evaluate_parent(questions, hits, index, {}, ks=(10, 20)).flat(),
    }
    actual = metrics_from_rows(rows, mode="hybrid", corpus_index=index)
    for key in METRIC_KEYS:
        assert actual[key] == pytest.approx(expected[key], abs=1e-6), key


def test_mode_filter_and_latency_percentiles() -> None:
    """В сводку попадают только строки нужного режима, p95 — nearest-rank."""
    rows = _rows() + (
        _row(
            "q3",
            ["h_1"],
            [("c1", "d1", "h_1")],
            mode="sparse_only",
            timings={
                "embedding_ms": 0.0,
                "sparse_ms": 40.0,
                "search_ms": 10.0,
                "rerank_ms": 0.0,
                "total_ms": 50.0,
            },
        ),
    )
    hybrid = latency_from_rows(rows, mode="hybrid")
    sparse = latency_from_rows(rows, mode="sparse_only")

    assert hybrid["samples"] == 2
    assert hybrid["total_p50_ms"] == pytest.approx(15.0)
    assert hybrid["total_p95_ms"] == pytest.approx(15.0)
    assert sparse["samples"] == 1
    assert sparse["total_p50_ms"] == pytest.approx(50.0)
    assert sparse["total_p95_ms"] == pytest.approx(50.0)
    assert sparse["embedding_p95_ms"] == pytest.approx(0.0)


def test_comparison_is_deterministic(tmp_path: Path) -> None:
    """Повторная сборка даёт байт-в-байт те же CSV/JSON."""
    results = tmp_path / "results"
    _write_run(results, RUN_ID, _rows())
    _write_run(results, SPARSE_RUN_ID, _rows(mode="sparse_only"), not_prod_path=True)
    specs = (
        ConfigSpec("2", "hybrid", "hybrid", RUN_ID),
        ConfigSpec("1", "sparse", "sparse_only", SPARSE_RUN_ID),
    )
    index = _corpus()

    first = build_comparison(
        specs, results_dir=results, corpus_index=index, chunker="recursive"
    )
    second = build_comparison(
        tuple(reversed(specs)),
        results_dir=results,
        corpus_index=index,
        chunker="recursive",
    )

    assert comparison_json(first) == comparison_json(second)
    assert comparison_csv(first) == comparison_csv(second)
    assert [row["config"] for row in first["configs"]] == ["1", "2"]
    assert first["configs"][0]["not_prod_path"] is True
    assert first["configs"][1]["not_prod_path"] is False

    csv_a, json_a = write_comparison(first, tmp_path / "a")
    csv_b, json_b = write_comparison(second, tmp_path / "b")
    assert csv_a.read_text(encoding="utf-8") == csv_b.read_text(encoding="utf-8")
    assert json_a.read_text(encoding="utf-8") == json_b.read_text(encoding="utf-8")
    assert len(csv_a.read_text(encoding="utf-8").splitlines()) == 3


def test_winner_criterion_prefers_ndcg10(tmp_path: Path) -> None:
    """Победитель — max nDCG@10; при равенстве — выше Recall@10."""
    results = tmp_path / "results"
    _write_run(results, RUN_ID, _rows())
    _write_run(results, SPARSE_RUN_ID, _rows(mode="sparse_only"), not_prod_path=True)
    specs = (
        ConfigSpec("1", "hybrid", "hybrid", RUN_ID),
        ConfigSpec("2", "sparse", "sparse_only", SPARSE_RUN_ID),
    )
    payload = build_comparison(
        specs,
        results_dir=results,
        corpus_index=_corpus(),
        chunker="recursive",
    )
    assert payload["winners"]["hybrid"]["config"] == "1"
    assert payload["winners"]["sparse_only"]["config"] == "2"
    assert "nDCG@10" in payload["winner_criterion"]
