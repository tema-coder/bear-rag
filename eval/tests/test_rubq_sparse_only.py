"""E7-T4: sparse-only выдача RuBQ прямыми ``query_points`` (offline).

Проверяется то, чего нет у hybrid-прогона: пометка ``not_prod_path``,
read-only характер (коллекции не меняются), сходимость метрик из
``per_query.jsonl`` с ``run.json`` и имя RuBQ-коллекции по подвыборке.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from eval.errors import EvalConfigError
from eval.rubq.load import RubqSubset
from eval.rubq.run import compute_rubq_metrics, index_rubq
from eval.rubq.sparse_only import run_rubq_sparse_only
from eval.store.collection import rubq_collection_name
from eval.store.stack import build_eval_stack
from rag_parser.core.config import Settings
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder

DIGEST = "c" * 64
SUBSET_SHA = "d" * 64
COLLECTION = "rag_eval_rubq_cccccccc_dddddddd"
SESSION, TENANT, SPACE = "eval-rubq", "eval", "rubq"


def _subset() -> RubqSubset:
    return RubqSubset(
        meta={"hash": {"subset_sha256": SUBSET_SHA}},
        passages=(
            {"passage_id": "1", "text": "alpha beta gamma"},
            {"passage_id": "2", "text": "delta epsilon"},
            {"passage_id": "3", "text": "zeta eta theta"},
        ),
        queries=(
            {"query_id": "10", "question_text": "alpha"},
            {"query_id": "20", "question_text": "delta"},
        ),
        qrels=(
            {"query_id": "10", "passage_id": "1", "rel": 1},
            {"query_id": "20", "passage_id": "2", "rel": 1},
        ),
    )


def _settings() -> Settings:
    return Settings(
        EMBEDDING_PROVIDER="stub",
        SPARSE_PROVIDER="stub",
        VECTOR_STORE="memory",
        EMBEDDING_DIM=64,
        QDRANT_COLLECTION=COLLECTION,
        DEFAULT_TENANT_ID=TENANT,
        DEFAULT_SPACE_ID=SPACE,
    )


@pytest.fixture()
def memory_client():
    from qdrant_client import QdrantClient

    client = QdrantClient(location=":memory:")
    try:
        yield client
    finally:
        client.close()


@pytest.fixture()
def indexed(memory_client):
    settings = _settings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stack = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        index_rubq(
            _subset(),
            stack=stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
        )
    return stack


def _run(memory_client, stack, results_dir: Path, **kwargs):
    return run_rubq_sparse_only(
        _subset(),
        stack=stack,
        client=memory_client,
        collection=COLLECTION,
        filters=RetrievalFilters.scoped(SESSION, TENANT, SPACE),
        results_dir=results_dir,
        run_id="20260101T000000Z-cccccccc",
        **kwargs,
    )


def test_sparse_only_marks_not_prod_path_and_writes_artifacts(
    tmp_path: Path, memory_client, indexed
) -> None:
    result = _run(memory_client, indexed, tmp_path)

    run = json.loads((result.out_dir / "run.json").read_text(encoding="utf-8"))
    assert run["not_prod_path"] is True
    assert run["mode"] == "sparse_only"
    assert run["stage"] == "rubq_sparse_only"
    assert run["collection"] == COLLECTION
    assert run["subset_sha256"] == SUBSET_SHA
    assert run["queries"] == 2 and run["queries_failed"] == 0
    assert set(run["ci95"]) == {"recall@10", "ndcg@10", "mrr@10"}
    assert (result.out_dir / "per_query.jsonl").is_file()
    assert (result.out_dir / "metrics.csv").is_file()


def test_sparse_only_metrics_match_per_query_recompute(
    tmp_path: Path, memory_client, indexed
) -> None:
    result = _run(memory_client, indexed, tmp_path)
    run = json.loads((result.out_dir / "run.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (result.out_dir / "per_query.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    hits_by_query = {
        row["query_id"]: tuple(
            (hit["passage_id"], hit["score"]) for hit in row["hits"]
        )
        for row in rows
    }
    recomputed = compute_rubq_metrics(
        [row["query_id"] for row in rows], _subset().qrels, hits_by_query
    )
    assert recomputed["metrics"] == run["metrics"]
    assert recomputed["ci95"] == run["ci95"]


def test_sparse_only_is_read_only_and_keeps_other_collections(
    tmp_path: Path, memory_client, indexed
) -> None:
    result = _run(memory_client, indexed, tmp_path)
    isolation = result.run["isolation"]
    assert isolation["other_collections_unchanged"] is True
    assert isolation["collections_before"] == isolation["collections_after"]
    assert isolation["collections_before"][COLLECTION] == 3


def test_sparse_only_rejects_non_eval_collection(
    tmp_path: Path, memory_client, indexed
) -> None:
    with pytest.raises(EvalConfigError):
        run_rubq_sparse_only(
            _subset(),
            stack=indexed,
            client=memory_client,
            collection="rag_dev",
            filters=RetrievalFilters.scoped(SESSION, TENANT, SPACE),
            results_dir=tmp_path,
        )


def test_rubq_collection_name_keeps_subset_suffix() -> None:
    name = rubq_collection_name(DIGEST, SUBSET_SHA)
    assert name == "rag_eval_rubq_cccccccc_dddddddd"
    assert rubq_collection_name("e" * 64, SUBSET_SHA) != name
    assert name.endswith(SUBSET_SHA[:8])


def test_cli_parses_rubq_sparse_only_flags() -> None:
    from eval.cli import _parser

    args = _parser().parse_args(
        ["rubq", "sparse-only", "--collection", COLLECTION, "--top-k", "50"]
    )
    assert args.rubq_command == "sparse-only"
    assert args.collection == COLLECTION
    assert args.top_k == 50
