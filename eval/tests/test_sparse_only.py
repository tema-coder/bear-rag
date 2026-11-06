"""E7-T1: sparse-only абляция прямыми ``query_points`` (offline, fake client)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from eval.config import EvalConfig, EvalPaths
from eval.harness.retrieval import Query
from eval.harness.sparse_only import run_sparse_only
from eval.metrics import CorpusChunk, CorpusIndex
from rag_parser.core.ports import ModelInfo, RetrievalFilters, SparseVector


class _FakeSparse:
    def __init__(self, vector: SparseVector) -> None:
        self._vector = vector
        self.queries: list[str] = []

    def encode_query(self, text: str) -> SparseVector:
        self.queries.append(text)
        return self._vector

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="sparse",
            provider="milco",
            model_name="milco_650m",
            revision="local-test",
            dimension=16,
            device="cpu",
            dtype="float32",
            max_tokens=512,
            loaded=True,
        )

    @property
    def weights(self):
        return {"weights_sha256": "abc"}

    @property
    def weights_sha256(self) -> str:
        return "abc"


class _FakeClient:
    def __init__(self, points) -> None:
        self.points = points
        self.calls: list[dict] = []

    def query_points(self, collection, **kwargs):
        self.calls.append({"collection": collection, **kwargs})
        return SimpleNamespace(points=self.points)


def _corpus() -> CorpusIndex:
    chunks = (
        CorpusChunk(
            chunk_id="c1",
            document_id="d1",
            text="Ответ находится здесь.",
            parent_id="h_1",
            chunk_order=0,
            sequence=0,
        ),
        CorpusChunk(
            chunk_id="c2",
            document_id="d1",
            text="Другой текст без ответа.",
            parent_id="h_2",
            chunk_order=1,
            sequence=1,
        ),
    )
    return CorpusIndex.from_chunks(chunks)


def _query() -> Query:
    return Query(
        question_id="q1",
        document_id="d1",
        question="Где ответ?",
        parent_ids=("h_1",),
        question_type="single_section",
        answer_span="Ответ",
        format="txt",
    )


def _point(chunk_id: str, payload: dict, score: float):
    return SimpleNamespace(id=chunk_id, payload=payload, score=score)


def test_sparse_only_uses_direct_query_points_and_full_metrics(tmp_path: Path) -> None:
    client = _FakeClient(
        [
            _point("c1", {"chunk_id": "c1", "document_id": "d1", "parent_id": "h_1"}, 3.0),
            _point("c2", {"chunk_id": "c2", "document_id": "d1", "parent_id": "h_2"}, 2.0),
        ]
    )
    stack = SimpleNamespace(sparse=_FakeSparse(SparseVector((1, 5), (0.5, 1.5))))
    config = EvalConfig(
        paths=EvalPaths(root=tmp_path, datasets=tmp_path, results=tmp_path / "results")
    )
    filters = RetrievalFilters.scoped("s", "t", "sp")

    result = run_sparse_only(
        config,
        stack=stack,
        client=client,
        queries=[_query()],
        corpus_index=_corpus(),
        index_run={
            "collection_name": "rag_eval_" + "a" * 64,
            "config_hash": "a" * 64,
            "chunker": "recursive",
            "run_id": "index-1",
            "sparse_model": "opensearch",
            "sparse_revision": "local-index",
        },
        filters=filters,
        results_dir=config.paths.results,
        run_id="run-1",
    )

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["collection"] == "rag_eval_" + "a" * 64
    assert call["using"] == "sparse"
    assert call["limit"] == 20
    assert call["query"].indices == [1, 5]
    assert call["query"].values == [0.5, 1.5]
    assert call["query_filter"] is not None

    assert result.run["not_prod_path"] is True
    assert result.run["stage"] == "sparse_only_ablation"
    assert result.run["queries_total"] == 1
    assert result.run["sparse_model_matches_index"] is False
    # Провенанс sparse-модели (E7-T5): модель из ENV и ревизия из индексации.
    assert result.run["sparse_model"] == "milco_650m"
    assert result.run["sparse_revision"] == "local-test"
    assert result.run["sparse_device"] == "cpu"
    assert result.run["index_sparse_revision"] == "local-index"
    metrics = result.run["metrics"]
    for name in (
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@20",
        "ndcg@5",
        "ndcg@10",
        "ndcg@20",
        "mrr@10",
        "mrr@20",
        "precision@5",
        "precision@10",
        "precision@20",
        "parent_recall@10",
        "parent_recall@20",
        "answer_containment@10",
        "answer_containment@20",
    ):
        assert name in metrics, name
    assert metrics["recall@1"] == 1.0
    assert (result.out_dir / "sparse_only.json").is_file()
    assert (result.out_dir / "sparse_only.csv").is_file()
    assert (result.out_dir / "per_query.jsonl").is_file()


def test_sparse_only_skips_rpc_for_empty_vector(tmp_path: Path) -> None:
    client = _FakeClient([])
    stack = SimpleNamespace(sparse=_FakeSparse(SparseVector((), ())))
    config = EvalConfig(
        paths=EvalPaths(root=tmp_path, datasets=tmp_path, results=tmp_path / "results")
    )

    result = run_sparse_only(
        config,
        stack=stack,
        client=client,
        queries=[_query()],
        corpus_index=_corpus(),
        index_run={
            "collection_name": "rag_eval_" + "b" * 64,
            "config_hash": "b" * 64,
            "chunker": "recursive",
        },
        filters=RetrievalFilters.scoped("s", "t", "sp"),
        results_dir=config.paths.results,
        run_id="run-2",
    )

    assert client.calls == []
    assert result.run["empty_sparse_queries"] == 1
    assert result.run["metrics"]["recall@10"] == 0.0
