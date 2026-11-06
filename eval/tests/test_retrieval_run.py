"""Retrieval-прогон E3-T3: журнал, тайминги, dense-only, метрики (offline).

Контур — stub-провайдеры + ``InMemoryVectorStore``: ни сети, ни весов, ни
Qdrant. Проверяются контракты ``per_query.jsonl`` (REQ-25), абляция
``dense_only`` (REQ-19), изоляция ошибок запроса (REQ-16) и совпадение
метрик ``run.json`` с пересчётом из журнала через ``eval/metrics`` (AC-4).
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid5

import pytest

from eval.config import EvalConfig
from eval.errors import EvalRunError
from eval.harness.composition import EvalStack, build_stack, make_smoke_settings
from eval.harness.retrieval import (
    MODES,
    QUERY_STAGE,
    TIMING_FIELDS,
    HitRecord,
    Query,
    QueryRecord,
    compute_mode_metrics,
    load_corpus_index,
    run_queries,
    run_retrieval,
)
from eval.io.jsonl import read_json, read_jsonl
from eval.metrics import (
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    GoldUnit,
    Hit,
    evaluate_retrieval,
)
from rag_parser.application.dto import SearchResult, SearchTimings
from rag_parser.core.entities import Chunk
from rag_parser.core.errors import InvalidQueryError
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store.memory import InMemoryVectorStore

DOC_A = "11111111-1111-4111-8111-111111111111"
DOC_B = "22222222-2222-4222-8222-222222222222"
SESSION = "eval-test"
TENANT = "00000000-0000-0000-0000-000000000001"
SPACE = "00000000-0000-0000-0000-000000000002"

_NAMESPACE = UUID("e1a40000-0000-4000-8000-0000000000aa")

#: (chunk_id, document_id, parent_id, sequence, chunk_order)
CHUNK_SPECS: tuple[tuple[str, str, str, int, int], ...] = (
    ("a0", DOC_A, "h_1", 0, 0),
    ("a1", DOC_A, "h_1", 1, 1),
    ("a2", DOC_A, "h_1", 2, 2),
    ("a3", DOC_A, "h_1", 3, 3),
    ("a4", DOC_A, "h_1", 4, 4),
    ("a5", DOC_A, "h_2", 5, 0),
    ("a6", DOC_A, "h_2", 6, 1),
    ("b0", DOC_B, "h_1", 0, 0),
    ("b1", DOC_B, "h_1", 1, 1),
    ("b2", DOC_B, "h_1", 2, 2),
    ("b3", DOC_B, "h_1", 3, 3),
    ("b4", DOC_B, "h_1", 4, 4),
    ("b5", DOC_B, "h_1", 5, 5),
)

INDEX_RUN: dict[str, object] = {
    "run_id": "20261103T100501Z-aaaaaaaa",
    "config_hash": "a" * 64,
    "chunker": "recursive",
    "collection_name": "rag_eval_" + "a" * 64,
    "session_id": SESSION,
    "tenant_id": TENANT,
    "space_id": SPACE,
    "hnsw_ef": None,
    "effective_ef": 100,
    "sparse_model": "milco_300m",
    "sparse_revision": "local-f2dcb75387b6",
    "sparse_device": "cpu",
}


def _chunk_id(name: str) -> str:
    return str(uuid5(_NAMESPACE, name))


def _chunk(spec: tuple[str, str, str, int, int]) -> Chunk:
    name, document_id, parent_id, sequence, order = spec
    text = f"chunk {name} about the standard"
    return Chunk(
        id=uuid5(_NAMESPACE, name),
        document_id=UUID(document_id),
        document_version=1,
        sequence=sequence,
        text=text,
        token_count=len(text.split()),
        metadata={
            "block_type": "text",
            "parent_id": parent_id,
            "chunk_order": order,
        },
    )


def _corpus_index() -> CorpusIndex:
    return CorpusIndex.from_chunks(
        CorpusChunk(
            chunk_id=_chunk_id(name),
            document_id=document_id,
            text=f"chunk {name}",
            parent_id=parent_id,
            chunk_order=order,
            sequence=sequence,
        )
        for name, document_id, parent_id, sequence, order in CHUNK_SPECS
    )


def _queries() -> tuple[Query, ...]:
    return (
        Query(
            question_id="q_01",
            document_id=DOC_A,
            question="Какой стандарт применяется к форматам?",
            parent_ids=("h_1",),
            question_type="text",
            answer_span="DOCX; PDF",
            format="docx",
        ),
        Query(
            question_id="q_02",
            document_id=DOC_B,
            question="Какие категории специалистов указаны?",
            parent_ids=("h_1",),
            question_type="text",
            answer_span="аналитики",
            format="pdf",
        ),
        Query(
            question_id="q_03",
            document_id=DOC_A,
            question="Что относится к области применения?",
            parent_ids=("h_2",),
            question_type="multi_section",
            answer_span="область применения",
            format="docx",
        ),
    )


@pytest.fixture()
def filters() -> RetrievalFilters:
    return RetrievalFilters.scoped(SESSION, TENANT, SPACE)


@pytest.fixture()
def stack() -> EvalStack:
    """Stub-контур с проиндексированным мини-корпусом."""
    settings = make_smoke_settings()
    store = InMemoryVectorStore(settings)
    built = build_stack(
        settings,
        store,
        embedding=StubEmbeddingProvider(settings),
        sparse=StubSparseEncoder(settings),
    )
    for document_id in (DOC_A, DOC_B):
        chunks = tuple(
            _chunk(spec) for spec in CHUNK_SPECS if spec[1] == document_id
        )
        built.index_documents.execute(
            document_id=document_id,
            chunks=chunks,
            session_id=SESSION,
            filename=f"{document_id}.md",
            mime_type="text/markdown",
            document_version=1,
        )
    return built


def _run(
    stack: EvalStack,
    config: EvalConfig,
    filters: RetrievalFilters,
    out_root: Path,
    *,
    modes: tuple[str, ...] = ("hybrid", "dense_only"),
    queries: tuple[Query, ...] | None = None,
):
    return run_retrieval(
        config,
        chunker="recursive",
        stack=stack,
        queries=queries or _queries(),
        modes=modes,
        corpus_index=_corpus_index(),
        index_run=INDEX_RUN,
        filters=filters,
        results_dir=out_root,
        run_id="20261103T120000Z-aaaaaaaa",
    )


def test_run_queries_yields_record_with_five_timings(
    stack: EvalStack, eval_config: EvalConfig, filters: RetrievalFilters
) -> None:
    records = list(
        run_queries(
            stack, _queries(), config=eval_config, mode="hybrid", filters=filters
        )
    )
    assert len(records) == 3
    for record in records:
        assert record.error is None
        assert set(record.timings) == set(TIMING_FIELDS)
        assert all(value >= 0.0 for value in record.timings.values())
        components = sum(
            value for name, value in record.timings.items() if name != "total_ms"
        )
        assert record.timings["total_ms"] >= components
        assert record.hits
        assert [hit.rank for hit in record.hits] == list(
            range(1, len(record.hits) + 1)
        )


class _SpyStore(InMemoryVectorStore):
    """Запоминает sparse-векторы, дошедшие до хранилища."""

    def __init__(self, settings) -> None:
        super().__init__(settings)
        self.sparse_queries: list[object] = []

    def search_hybrid(
        self,
        dense,
        sparse,
        filters,
        top_k,
        prefetch=50,
        rrf_k=60,
    ):
        self.sparse_queries.append(sparse)
        return super().search_hybrid(
            dense, sparse, filters, top_k, prefetch=prefetch, rrf_k=rrf_k
        )


class _ExplodingSparse(StubSparseEncoder):
    """Любой вызов sparse-энкодера — ошибка: dense_only не должен его звать."""

    def encode(self, text):  # noqa: ANN001, ANN201
        raise AssertionError("sparse encode must not be called in dense_only")

    def encode_query(self, text):  # noqa: ANN001, ANN201
        raise AssertionError("sparse encode_query must not be called in dense_only")


def test_dense_only_sends_empty_sparse_and_skips_encoder(
    eval_config: EvalConfig, filters: RetrievalFilters
) -> None:
    settings = make_smoke_settings()
    store = _SpyStore(settings)
    built = build_stack(
        settings,
        store,
        embedding=StubEmbeddingProvider(settings),
        sparse=_ExplodingSparse(settings),
    )
    records = list(
        run_queries(
            built, _queries(), config=eval_config, mode="dense_only", filters=filters
        )
    )
    assert len(store.sparse_queries) == len(records)
    for vector in store.sparse_queries:
        assert vector.indices == ()
        assert vector.values == ()
    for record in records:
        assert record.error is None
        assert all(hit.sparse_score is None for hit in record.hits)


class _FailingSearch:
    """Обёртка SearchService: один запрос падает (REQ-16)."""

    def __init__(self, inner, fail_on: str) -> None:
        self._inner = inner
        self._fail_on = fail_on

    def search(self, query, filters, **kwargs):
        if query == self._fail_on:
            raise InvalidQueryError("synthetic query failure")
        return self._inner.search(query, filters, **kwargs)


def test_query_failure_isolated_and_written_to_failures(
    stack: EvalStack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    tmp_path: Path,
) -> None:
    queries = _queries()
    broken = replace(
        stack, search=_FailingSearch(stack.search, fail_on=queries[1].question)
    )
    result = _run(
        broken, eval_config, filters, tmp_path / "results", modes=("hybrid",)
    )

    failures = read_jsonl(result.out_dir / "failures.jsonl")
    assert len(failures) == 1
    assert failures[0]["stage"] == QUERY_STAGE
    assert failures[0]["question_id"] == queries[1].question_id
    assert failures[0]["mode"] == "hybrid"

    rows = read_jsonl(result.out_dir / "per_query.jsonl")
    assert len(rows) == len(queries)
    failed = [row for row in rows if row["error"] is not None]
    assert len(failed) == 1
    assert failed[0]["hits"] == []
    assert result.run["queries_failed"] == 1
    # Вопрос не выпадает из среднего: метрика считается по всем трём.
    assert result.run["metrics"]["retrieval"]["hybrid"]["overall"]["questions"] == 3


class _BadTimingSearch:
    """Возвращает результат с total_ms меньше суммы компонент."""

    def search(self, query, filters, **kwargs):
        return SearchResult(
            query=query,
            hits=(),
            timings=SearchTimings(
                embedding_ms=1.0,
                sparse_ms=1.0,
                search_ms=0.0,
                rerank_ms=0.0,
                total_ms=1.0,
            ),
            top_k=20,
            prefetch=50,
            rerank_candidates=50,
            use_rerank=False,
        )


def test_timing_contract_violation_raises(
    stack: EvalStack, eval_config: EvalConfig, filters: RetrievalFilters
) -> None:
    broken = replace(stack, search=_BadTimingSearch())
    with pytest.raises(EvalRunError):
        list(
            run_queries(
                broken,
                _queries()[:1],
                config=eval_config,
                mode="hybrid",
                filters=filters,
            )
        )


def test_per_query_jsonl_has_two_modes_and_restores_hits(
    stack: EvalStack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    tmp_path: Path,
) -> None:
    result = _run(stack, eval_config, filters, tmp_path / "results")
    rows = read_jsonl(result.out_dir / "per_query.jsonl")

    assert len(rows) == 2 * len(_queries())
    assert {row["mode"] for row in rows} == set(MODES)
    for row in rows:
        # Строка сериализуема без NaN/Inf и содержит 5 таймингов.
        json.dumps(row, ensure_ascii=False, allow_nan=False)
        assert set(row["timings"]) == set(TIMING_FIELDS)
        assert row["question_id"]
        assert isinstance(row["hits"], list)

    by_question: dict[str, set[str]] = {}
    for row in rows:
        by_question.setdefault(row["question_id"], set()).add(row["mode"])
    assert all(modes == set(MODES) for modes in by_question.values())


def test_run_metrics_match_recomputation_from_per_query(
    stack: EvalStack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    tmp_path: Path,
) -> None:
    result = _run(stack, eval_config, filters, tmp_path / "results")
    rows = read_jsonl(result.out_dir / "per_query.jsonl")
    run = read_json(result.out_dir / "run.json")
    index = _corpus_index()
    queries = _queries()
    gold = tuple(
        GoldQuestion(
            question_id=query.question_id,
            document_id=query.document_id,
            parent_ids=query.parent_ids,
            answer_span=query.answer_span,
        )
        for query in queries
    )
    by_format = {query.question_id: query.format for query in queries}
    by_document = {query.question_id: query.document_id for query in queries}

    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        hits_by_question = {
            row["question_id"]: tuple(
                Hit(
                    chunk_id=hit["chunk_id"],
                    document_id=hit["document_id"],
                    parent_id=hit["parent_id"],
                    rank=hit["rank"],
                )
                for hit in row["hits"]
            )
            for row in mode_rows
        }
        expected = evaluate_retrieval(
            gold,
            hits_by_question,
            index,
            ks=(1, 5, 10, 20),
            by_format=by_format,
            by_document=by_document,
        )
        overall = run["metrics"]["retrieval"][mode]["overall"]
        for name, value in expected.flat().items():
            assert overall[name] == pytest.approx(value, abs=1e-9)
        assert overall["questions"] == expected.questions
        for label, values in expected.by_format.items():
            stored = run["metrics"]["retrieval"][mode]["by_format"][label]
            for name, value in values.items():
                assert stored[name] == pytest.approx(value, abs=1e-9)


def test_manual_three_queries_five_hits_match_retrieval_module() -> None:
    index = _corpus_index()
    queries = _queries()
    rank_order = (
        ("a0", "a1", "b0", "a2", "b1"),
        ("b0", "a0", "b1", "a1", "b2"),
        ("a5", "a6", "a0", "b0", "a1"),
    )
    records: list[QueryRecord] = []
    hits_by_question: dict[str, tuple[Hit, ...]] = {}
    for query, names in zip(queries, rank_order):
        hits = tuple(
            Hit(
                chunk_id=_chunk_id(name),
                document_id=(
                    DOC_A if name.startswith("a") else DOC_B
                ),
                parent_id="h_1",
                rank=position,
            )
            for position, name in enumerate(names, start=1)
        )
        hits_by_question[query.question_id] = hits
        records.append(
            QueryRecord(
                question_id=query.question_id,
                document_id=query.document_id,
                question_type=query.question_type,
                parent_ids=query.parent_ids,
                answer_span=query.answer_span,
                mode="hybrid",
                hits=tuple(
                    HitRecord(
                        chunk_id=hit.chunk_id,
                        document_id=hit.document_id,
                        parent_id=hit.parent_id,
                        rank=hit.rank,
                        score=1.0 / hit.rank,
                        dense_score=1.0 / hit.rank,
                        sparse_score=None,
                        rrf_score=1.0 / hit.rank,
                    )
                    for hit in hits
                ),
                timings={name: 0.0 for name in TIMING_FIELDS},
            )
        )

    expected = evaluate_retrieval(
        tuple(
            GoldQuestion(
                question_id=query.question_id,
                document_id=query.document_id,
                parent_ids=query.parent_ids,
                answer_span=query.answer_span,
            )
            for query in queries
        ),
        hits_by_question,
        index,
        ks=(1, 5, 10, 20),
        by_format={query.question_id: query.format for query in queries},
        by_document={query.question_id: query.document_id for query in queries},
    )
    actual = compute_mode_metrics(queries, records, index)
    assert actual.questions == expected.questions == 3
    for name, value in expected.flat().items():
        assert actual.flat()[name] == pytest.approx(value, abs=1e-9)


def test_metrics_csv_long_format(
    stack: EvalStack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    tmp_path: Path,
) -> None:
    result = _run(stack, eval_config, filters, tmp_path / "results")
    with (result.out_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    assert list(rows[0]) == ["mode", "scope", "metric", "k", "value", "n"]
    assert {row["mode"] for row in rows} == set(MODES)
    assert {row["scope"] for row in rows} >= {"overall", "format=docx", "format=pdf"}
    recall10 = [
        row
        for row in rows
        if row["mode"] == "hybrid"
        and row["scope"] == "overall"
        and row["metric"] == "recall"
        and row["k"] == "10"
    ]
    assert len(recall10) == 1
    assert float(recall10[0]["value"]) >= 0.0
    assert int(recall10[0]["n"]) == 3


def test_run_json_fixes_contract_fields(
    stack: EvalStack,
    eval_config: EvalConfig,
    filters: RetrievalFilters,
    tmp_path: Path,
) -> None:
    result = _run(stack, eval_config, filters, tmp_path / "results")
    run = result.run
    assert run["hnsw_ef"] is None
    assert run["effective_ef"] == 100
    assert run["top_k"] == 20
    assert run["prefetch"] == 50
    assert run["rrf_k"] == 60
    assert run["use_rerank"] is False
    assert run["queries_total"] == 3
    assert run["queries_failed"] == 0
    assert run["modes"] == ["hybrid", "dense_only"]
    assert run["per_query_rows"] == 6
    assert set(run["latency"]) == set(MODES)
    assert "total_p50_ms" in run["latency"]["hybrid"]
    assert "total_p95_ms" in run["latency"]["hybrid"]
    assert set(run["metrics"]["retrieval"]) == set(MODES)
    # Провенанс sparse-модели (E7-T5): аудит T7 связывает retrieval с MILCO-коллекцией.
    assert run["sparse_model"] == "milco_300m"
    assert run["sparse_revision"] == "local-f2dcb75387b6"
    assert run["sparse_device"] == "cpu"


def test_load_corpus_index_from_artifacts(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    artifact = {
        "document_id": DOC_A,
        "chunker": "recursive",
        "chunks_total": 2,
        "chunks": [
            {
                "chunk_id": _chunk_id("a0"),
                "parent_id": "h_1",
                "sequence": 0,
                "chunk_order": 0,
                "text": "chunk a0",
            },
            {
                "chunk_id": _chunk_id("a1"),
                "parent_id": "h_1",
                "sequence": 1,
                "chunk_order": 1,
                "text": "chunk a1",
            },
        ],
    }
    (chunks_dir / f"{DOC_A}.recursive.json").write_text(
        json.dumps(artifact), encoding="utf-8"
    )
    index = load_corpus_index(chunks_dir, "recursive")
    assert index.chunk_count(GoldUnit(DOC_A, "h_1")) == 2
    assert index.n_relevant((GoldUnit(DOC_A, None),)) == 2
