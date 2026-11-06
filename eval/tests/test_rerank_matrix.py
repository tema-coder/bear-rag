"""Реранк 20/30/50: сетка, прогревочные, бюджет- и RSS-guard (E4-T3).

Тесты offline: stub-провайдеры, ``InMemoryVectorStore`` и stub-реранкер с
управляемой задержкой. Ни сети, ни весов, ни Qdrant.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from uuid import UUID, uuid5

import pytest

from eval.config import EvalConfig
from eval.errors import EvalMemoryError
from eval.harness.composition import EvalStack, build_stack, make_smoke_settings
from eval.harness.rerank import (
    RerankRecord,
    run_rerank_matrix,
    select_rerank_questions,
    summarize,
)
from eval.harness.retrieval import Query, QueryRecord
from eval.io.jsonl import read_json
from eval.metrics import CorpusChunk, CorpusIndex
from rag_parser.core.entities import Chunk
from rag_parser.core.ports import ModelInfo, RetrievalFilters, Reranker
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store.memory import InMemoryVectorStore

DOC_A = "11111111-1111-4111-8111-111111111111"
SESSION = "eval-test"
TENANT = "00000000-0000-0000-0000-000000000001"
SPACE = "00000000-0000-0000-0000-000000000002"
NAMESPACE = UUID("e1a40000-0000-4000-8000-0000000000bb")
INDEX_RUN: dict[str, object] = {
    "run_id": "20261103T100501Z-bbbbbbbb",
    "config_hash": "b" * 64,
    "chunker": "recursive",
    "collection_name": "rag_eval_" + "b" * 64,
    "session_id": SESSION,
    "tenant_id": TENANT,
    "space_id": SPACE,
    "embedder_model": "stub",
    "sparse_model": "stub-sparse",
    "sparse_revision": "stub-rev",
    "sparse_device": "cpu",
}
N_QUESTIONS = 20
N_CHUNKS = 20


class SlowStubReranker(Reranker):
    """Stub-реранкер с задержкой и счётчиком вызовов."""

    def __init__(self, delay_s: float = 0.001) -> None:
        self.delay_s = float(delay_s)
        self.calls = 0

    def rerank(self, query: str, passages) -> list[float]:  # noqa: ANN001
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        return [float(len(passages) - index) for index in range(len(passages))]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="rerank",
            provider="stub",
            model_name="stub-slow",
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=2048,
            loaded=True,
        )


def _chunk_id(index: int) -> str:
    return str(uuid5(NAMESPACE, f"c{index}"))


def _chunk(index: int) -> Chunk:
    text = f"chunk {index} about the standard and formats"
    return Chunk(
        id=uuid5(NAMESPACE, f"c{index}"),
        document_id=UUID(DOC_A),
        document_version=1,
        sequence=index,
        text=text,
        token_count=len(text.split()),
        metadata={
            "block_type": "text",
            "parent_id": "h_1",
            "chunk_order": index,
        },
    )


def _corpus_index() -> CorpusIndex:
    return CorpusIndex.from_chunks(
        CorpusChunk(
            chunk_id=_chunk_id(index),
            document_id=DOC_A,
            text=f"chunk {index}",
            parent_id="h_1",
            chunk_order=index,
            sequence=index,
        )
        for index in range(N_CHUNKS)
    )


def _questions() -> tuple[Query, ...]:
    types = ("text", "table", "multi_section")
    formats = ("pdf", "docx")
    return tuple(
        Query(
            question_id=f"q_{index:02d}",
            document_id=DOC_A,
            question=f"Какой стандарт применяется к формату {index}?",
            parent_ids=("h_1",),
            question_type=types[index % len(types)],
            answer_span=f"ответ {index}",
            format=formats[index % len(formats)],
        )
        for index in range(N_QUESTIONS)
    )


@pytest.fixture()
def filters() -> RetrievalFilters:
    return RetrievalFilters.scoped(SESSION, TENANT, SPACE)


@pytest.fixture()
def stack() -> tuple[EvalStack, SlowStubReranker]:
    settings = make_smoke_settings()
    reranker = SlowStubReranker()
    store = InMemoryVectorStore(settings)
    built = build_stack(
        settings,
        store,
        embedding=StubEmbeddingProvider(settings),
        sparse=StubSparseEncoder(settings),
        reranker=reranker,
    )
    built.index_documents.execute(
        document_id=DOC_A,
        chunks=tuple(_chunk(index) for index in range(N_CHUNKS)),
        session_id=SESSION,
        filename="doc.md",
        mime_type="text/markdown",
        document_version=1,
    )
    return built, reranker


def _run(
    stack: EvalStack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    out_root: Path,
    *,
    repeats: int = 3,
    budget_minutes: float = 110.0,
    questions: tuple[Query, ...] | None = None,
):
    return run_rerank_matrix(
        stack,
        questions or _questions(),
        filters=filters,
        config=eval_config,
        corpus_index=_corpus_index(),
        index_run=INDEX_RUN,
        results_dir=out_root,
        repeats=repeats,
        warmup=3,
        prefetch=50,
        top_k=10,
        budget_minutes=budget_minutes,
        run_id="20261104T120000Z-bbbbbbbb",
    )


# --- Стратификация ----------------------------------------------------- #


def test_select_rerank_questions_is_stratified_and_deterministic() -> None:
    selected = select_rerank_questions(_questions(), n=20, seed=42)

    assert len(selected) == 20
    assert len(set(selected)) == 20
    assert selected == tuple(sorted(selected))
    # Фикстура: 2 формата × 3 типа; 20 вопросов покрывают всё.
    by_id = {query.question_id: query for query in _questions()}
    formats = {by_id[question_id].format for question_id in selected}
    types = {by_id[question_id].question_type for question_id in selected}
    assert formats >= {"pdf", "docx"}
    assert types == {"text", "table", "multi_section"}
    # Тот же seed — тот же набор.
    assert select_rerank_questions(_questions(), n=20, seed=42) == selected


def test_select_rerank_questions_respects_limit() -> None:
    selected = select_rerank_questions(_questions(), n=5, seed=42)
    assert len(selected) == 5
    assert len(set(selected)) == 5


# --- Сетка 9 точек ----------------------------------------------------- #


def test_matrix_has_nine_points_and_expected_calls(
    stack, eval_config: EvalConfig, filters: RetrievalFilters, tmp_path: Path
) -> None:
    built, reranker = stack
    result = _run(built, eval_config, filters, tmp_path / "results")

    # 9 точек = 3 кандидата × 3 повтора; 9 × 20 вопросов = 180 вызовов.
    # «9 × 3 × 20» из §Тесты задачи удваивает повторы (AC-6: 9 точек уже
    # включают 3 повтора).
    assert len(result.records) == 9 * N_QUESTIONS
    assert len(result.table) == 9
    assert result.run["repeats_used"] == 3
    assert result.run["budget_guard"]["triggered"] is False
    # Прогревочные вызовы не входят в статистику, но модель греют.
    warmup = result.run["warmup"]
    assert warmup["queries"] == 3
    assert warmup["excluded_from_stats"] is True
    assert len(warmup["samples"]) == 3
    assert reranker.calls == 3 + 9 * N_QUESTIONS

    for record in result.records:
        assert record.record.error is None
        assert record.record.timings["rerank_ms"] > 0.0
        assert record.record.timings["total_ms"] >= record.record.timings["rerank_ms"]

    assert {(row["candidate"], row["repeat"]) for row in result.table} == {
        (candidate, repeat)
        for candidate in (20, 30, 50)
        for repeat in (1, 2, 3)
    }
    for row in result.table:
        assert row["samples"] == N_QUESTIONS
        assert 0.0 <= row["ndcg_10"] <= 1.0
        assert 0.0 <= row["recall_10"] <= 1.0


def test_matrix_writes_artifacts(
    stack, eval_config: EvalConfig, filters: RetrievalFilters, tmp_path: Path
) -> None:
    built, _ = stack
    result = _run(built, eval_config, filters, tmp_path / "results")

    payload = read_json(result.out_dir / "rerank.json")
    assert len(payload["records"]) == 9 * N_QUESTIONS
    assert len(payload["table"]) == 9
    assert payload["status"] == "ok"
    assert payload["questions"] == [query.question_id for query in _questions()]
    assert payload["candidates"] == [20, 30, 50]
    assert payload["top_k"] == 10
    assert payload["prefetch"] == 50
    # Провенанс sparse-модели (E7-T5): аудит T7 связывает реранк с MILCO-коллекцией.
    assert payload["sparse_model"] == "stub-sparse"
    assert payload["sparse_revision"] == "stub-rev"
    assert payload["sparse_device"] == "cpu"

    run = read_json(result.out_dir / "run.json")
    assert "records" not in run
    assert run["sparse_model"] == "stub-sparse"
    assert run["sparse_revision"] == "stub-rev"
    assert run["sparse_device"] == "cpu"
    assert run["rerank"]["questions"] == payload["questions"]
    assert run["rerank"]["candidates"] == [20, 30, 50]
    assert run["rerank"]["repeats_used"] == 3
    assert "budget_guard" in run["rerank"]
    assert len(run["rerank"]["table"]) == 9
    # Прогон реранка не должен выглядеть как прогон индексации.
    assert "session_id" not in run

    with (result.out_dir / "rerank.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert set(rows[0]) >= {
        "candidate",
        "repeat",
        "rerank_p50_ms",
        "rerank_p95_ms",
        "ndcg_10",
        "recall_10",
    }


# --- Перцентили -------------------------------------------------------- #


def _fake_record(
    question: Query, rerank_ms: float, total_ms: float, *, candidate: int = 20
) -> RerankRecord:
    record = QueryRecord(
        question_id=question.question_id,
        document_id=question.document_id,
        question_type=question.question_type,
        parent_ids=question.parent_ids,
        answer_span=question.answer_span,
        mode=f"rerank_candidates={candidate}",
        hits=(),
        timings={
            "embedding_ms": 0.0,
            "sparse_ms": 0.0,
            "search_ms": 0.0,
            "rerank_ms": rerank_ms,
            "total_ms": total_ms,
        },
    )
    return RerankRecord(candidate=candidate, repeat=1, query=question, record=record)


def test_summarize_percentiles_nearest_rank() -> None:
    questions = _questions()[:4]
    records = tuple(
        _fake_record(query, rerank, total)
        for query, rerank, total in zip(
            questions, (1.0, 2.0, 3.0, 4.0), (10.0, 20.0, 30.0, 40.0)
        )
    )

    summary = summarize(
        records,
        questions,
        _corpus_index(),
        candidates=(20,),
        repeats_used=1,
    )

    row = summary["table"][0]
    assert row["rerank_p50_ms"] == 2.0
    assert row["rerank_p95_ms"] == 4.0
    assert row["total_p50_ms"] == 20.0
    assert row["total_p95_ms"] == 40.0
    assert row["samples"] == 4
    assert row["queries_failed"] == 0
    assert summary["by_candidate"][0]["rerank_p50_ms"] == 2.0


def test_summarize_counts_failed_queries() -> None:
    question = _questions()[0]
    failed = QueryRecord(
        question_id=question.question_id,
        document_id=question.document_id,
        question_type=question.question_type,
        parent_ids=question.parent_ids,
        answer_span=question.answer_span,
        mode="rerank_candidates=20",
        hits=(),
        timings={
            "embedding_ms": 0.0,
            "sparse_ms": 0.0,
            "search_ms": 0.0,
            "rerank_ms": 0.0,
            "total_ms": 0.0,
        },
        error="boom",
        error_type="RuntimeError",
    )
    records = (
        RerankRecord(candidate=20, repeat=1, query=question, record=failed),
        _fake_record(question, 1.0, 2.0),
    )

    summary = summarize(
        records, (question,), _corpus_index(), candidates=(20,), repeats_used=1
    )
    assert summary["table"][0]["samples"] == 1
    assert summary["table"][0]["queries_failed"] == 1


# --- Бюджет-гард ------------------------------------------------------- #


def test_budget_guard_falls_back_to_two_repeats(
    stack, eval_config: EvalConfig, filters: RetrievalFilters, tmp_path: Path
) -> None:
    built, _ = stack
    result = _run(
        built,
        eval_config,
        filters,
        tmp_path / "results",
        repeats=3,
        budget_minutes=1e-6,
    )

    guard = result.run["budget_guard"]
    assert guard["triggered"] is True
    assert guard["repeats_requested"] == 3
    assert result.run["repeats_used"] == 2
    assert guard["repeats_used"] == 2
    assert guard["forecast_minutes"] > guard["budget_minutes"]
    assert "2 repeats" in guard["note"]
    assert len(result.records) == 6 * N_QUESTIONS
    assert len(result.table) == 6
    assert {row["repeat"] for row in result.table} == {1, 2}


# --- RSS-guard --------------------------------------------------------- #


def test_rss_guard_blocks_before_rerank_phase(
    stack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built, reranker = stack
    monkeypatch.setattr(
        "eval.harness.rerank.peak_rss_mb", lambda: 9500.0
    )

    with pytest.raises(EvalMemoryError):
        _run(built, eval_config, filters, tmp_path / "results")

    run = read_json(
        tmp_path / "results" / "20261104T120000Z-bbbbbbbb" / "run.json"
    )
    assert run["status"] == "blocked_memory"
    assert run["peak_rss_mb"] == 9500.0
    assert run["rss_limit_mb"] == 9000.0
    assert run["guard_stage"] == "before_rerank"
    assert run["rerank"]["table"] == []
    assert run["rerank"]["repeats_used"] == 0
    assert "memory guard tripped" in run["error"]
    # Реранкер не вызывался: guard стоит до фазы.
    assert reranker.calls == 0
