"""Тесты RuBQ 2.0 baseline: метрики, bootstrap, warm-gate, regex, cleanup (E4-T2).

Offline: ``QdrantClient(location=":memory:")`` + stub-провайдеры, без весов и
сети. Live-проверки не нужны: HNSW/payload на local mode не проверяются, но
логика харнесса (создание/верификация/cleanup/warm-gate) полностью покрыта.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.errors import EvalConfigError
from eval.metrics.bootstrap import bootstrap_ci
from eval.rubq.load import RubqSubset
from eval.rubq.run import (
    compute_rubq_metrics,
    index_rubq,
    run_rubq,
)
from eval.store.collection import (
    EVAL_RUBQ_RE,
    create_eval_collection,
    delete_eval_collections,
    require_eval_name,
)
from eval.store.stack import build_eval_stack
from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder

DIGEST = "a" * 64
SUBSET_SHA = "b" * 64
COLLECTION = "rag_eval_rubq_aaaaaaaa_bbbbbbbb"
E3_COLLECTION = "rag_eval_" + "e" * 64
SESSION = "eval-rubq"
TENANT = "eval"
SPACE = "rubq"


# --------------------------------------------------------------------------- #
# Фикстуры
# --------------------------------------------------------------------------- #


def _passage(uid: int, text: str) -> dict:
    return {
        "passage_id": str(uid),
        "page_id": 1000 + uid,
        "text": text,
        "n_chars": len(text),
        "text_sha256": "0" * 64,
    }


def _query(qid: int, text: str) -> dict:
    return {
        "query_id": str(qid),
        "question_text": text,
        "n_words": len(text.split()),
        "tags": [],
        "answer_text": "",
        "split": "dev",
    }


def _subset(
    passages: list[dict] | None = None,
    queries: list[dict] | None = None,
    qrels: list[dict] | None = None,
    *,
    subset_sha256: str = SUBSET_SHA,
) -> RubqSubset:
    passages = passages or [
        _passage(1, "alpha beta gamma"),
        _passage(2, "delta epsilon"),
        _passage(3, "zeta eta theta"),
    ]
    queries = queries or [
        _query(10, "alpha"),
        _query(20, "delta"),
    ]
    qrels = qrels or [
        {"query_id": "10", "passage_id": "1", "rel": 1},
        {"query_id": "20", "passage_id": "2", "rel": 1},
    ]
    return RubqSubset(
        meta={"hash": {"subset_sha256": subset_sha256}},
        passages=tuple(passages),
        queries=tuple(queries),
        qrels=tuple(qrels),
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
def rubq_stack(memory_client):
    settings = _settings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )


def _index(
    memory_client,
    stack,
    *,
    subset: RubqSubset | None = None,
    rebuild: bool = False,
    cache_dir: Path | None = None,
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return index_rubq(
            subset or _subset(),
            stack=stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            rebuild=rebuild,
            cache_dir=cache_dir,
        )


def _filters() -> RetrievalFilters:
    return RetrievalFilters.scoped(SESSION, TENANT, SPACE)


# --------------------------------------------------------------------------- #
# Метрики (ручные значения до 1e-9)
# --------------------------------------------------------------------------- #


def test_metrics_hand_computed_multi_gold_and_empty_hits() -> None:
    query_ids = ["1", "2", "3", "4"]
    qrels = [
        {"query_id": "1", "passage_id": "1", "rel": 1},
        {"query_id": "1", "passage_id": "2", "rel": 1},
        {"query_id": "2", "passage_id": "5", "rel": 1},
        {"query_id": "3", "passage_id": "7", "rel": 1},
        {"query_id": "4", "passage_id": "8", "rel": 1},
    ]
    hits = {
        "1": [("2", 0.9), ("3", 0.8), ("1", 0.7)],
        "2": [("6", 1.0), ("5", 0.5)],
        "3": [],
        "4": [("8", 0.1)],
    }

    result = compute_rubq_metrics(query_ids, qrels, hits)
    metrics = result["metrics"]

    ndcg_q1 = (1.0 / math.log2(2) + 1.0 / math.log2(4)) / (
        1.0 / math.log2(2) + 1.0 / math.log2(3)
    )
    ndcg_q2 = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
    expected_ndcg = (ndcg_q1 + ndcg_q2 + 0.0 + 1.0) / 4.0

    assert metrics["recall@10"] == pytest.approx(0.75, abs=1e-12)
    assert metrics["recall@50"] == pytest.approx(0.75, abs=1e-12)
    assert metrics["mrr@10"] == pytest.approx(0.625, abs=1e-12)
    assert metrics["ndcg@10"] == pytest.approx(expected_ndcg, abs=1e-12)
    assert metrics["hit_rate@50"] == pytest.approx(0.75, abs=1e-12)
    assert result["n_queries_without_hit"] == 1
    assert result["usable_queries"] == 4
    assert result["n_gold_in_subset"] == {"min": 1, "median": 1.0, "max": 2}


def test_metrics_idcg_uses_all_gold_of_query() -> None:
    result = compute_rubq_metrics(
        ["1"],
        [
            {"query_id": "1", "passage_id": "10", "rel": 1},
            {"query_id": "1", "passage_id": "11", "rel": 1},
        ],
        {"1": [("11", 1.0)]},
    )
    expected = 1.0 / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert result["metrics"]["ndcg@10"] == pytest.approx(expected, abs=1e-12)


def test_metrics_idcg_zero_returns_zero() -> None:
    result = compute_rubq_metrics(["1"], [], {"1": [("1", 1.0)]})
    assert result["metrics"]["ndcg@10"] == 0.0
    assert result["metrics"]["recall@10"] == 0.0
    assert result["metrics"]["mrr@10"] == 0.0
    assert result["usable_queries"] == 0


def test_metrics_empty_hits_are_zero_and_stay_in_denominator() -> None:
    result = compute_rubq_metrics(
        ["1", "2"],
        [{"query_id": "1", "passage_id": "1", "rel": 1}],
        {},
    )
    assert result["metrics"]["recall@10"] == 0.0
    assert result["metrics"]["mrr@10"] == 0.0
    assert result["queries"] == 2
    assert result["n_queries_without_hit"] == 2


def test_metrics_tie_break_is_numeric_uid() -> None:
    # Одинаковый скор: без tie-break порядок мог бы поставить 3 раньше 1.
    result = compute_rubq_metrics(
        ["1"],
        [{"query_id": "1", "passage_id": "1", "rel": 1}],
        {"1": [("3", 0.5), ("1", 0.5)]},
    )
    assert result["metrics"]["mrr@10"] == 1.0


def test_metrics_deduplicates_hits() -> None:
    result = compute_rubq_metrics(
        ["1"],
        [{"query_id": "1", "passage_id": "1", "rel": 1}],
        {"1": [("1", 0.9), ("1", 0.8)]},
    )
    assert result["metrics"]["mrr@10"] == 1.0
    assert result["metrics"]["ndcg@10"] == 1.0


def test_metrics_ci95_keys_and_n() -> None:
    result = compute_rubq_metrics(
        ["1", "2"],
        [{"query_id": "1", "passage_id": "1", "rel": 1}],
        {"1": [("1", 1.0)], "2": []},
    )
    assert set(result["ci95"]) == {"recall@10", "ndcg@10", "mrr@10"}
    for interval in result["ci95"].values():
        assert interval["lo"] <= interval["value"] <= interval["hi"]


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #


def test_bootstrap_is_deterministic() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0]
    first = bootstrap_ci(values, n=200, seed=42)
    second = bootstrap_ci(values, n=200, seed=42)
    assert first == second
    assert first[0] == pytest.approx(0.6, abs=1e-12)


def test_bootstrap_constant_array() -> None:
    mean, lo, hi = bootstrap_ci([0.5] * 10, n=100, seed=42)
    assert mean == pytest.approx(0.5, abs=1e-12)
    assert lo == pytest.approx(0.5, abs=1e-12)
    assert hi == pytest.approx(0.5, abs=1e-12)


def test_bootstrap_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], n=0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], alpha=0.0)
    assert bootstrap_ci([], n=10) == (0.0, 0.0, 0.0)


# --------------------------------------------------------------------------- #
# Имя коллекции и cleanup
# --------------------------------------------------------------------------- #


def test_rubq_regex_accepts_only_canonical_names() -> None:
    assert EVAL_RUBQ_RE.fullmatch(COLLECTION)
    assert require_eval_name(COLLECTION) == COLLECTION
    assert require_eval_name("rag_eval_" + "a" * 64) == "rag_eval_" + "a" * 64
    for name in (
        "rag_eval_rubq_deadbeef",
        "rag_eval_rubq_aaaaaaaa",
        "rag_eval_rubq_AAAAAAAA_BBBBBBBB",
        "rag_eval_rubq_aaaaaaaa_bbbbbbbb_extra",
        "rag_eval_" + "a" * 63,
        "rag_eval_" + "a" * 65,
        "rag_dev",
    ):
        with pytest.raises(ConfigurationError):
            require_eval_name(name)


class _FakeClient:
    """Минимальный клиент для проверки cleanup-фильтра без Qdrant."""

    def __init__(self, names: list[str]) -> None:
        self.names = list(names)
        self.deleted: list[str] = []

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.names]
        )

    def delete_collection(self, collection_name: str) -> bool:
        self.deleted.append(collection_name)
        self.names.remove(collection_name)
        return True

    def collection_exists(self, name: str) -> bool:
        return name in self.names


def test_cleanup_deletes_both_patterns_but_not_malformed_or_rag_dev() -> None:
    fake = _FakeClient(
        [
            E3_COLLECTION,
            COLLECTION,
            "rag_eval_rubq_deadbeef",
            "rag_dev",
        ]
    )
    deleted = delete_eval_collections(fake)
    assert deleted == [E3_COLLECTION, COLLECTION]
    assert set(fake.names) == {"rag_eval_rubq_deadbeef", "rag_dev"}


def test_cleanup_by_name_keeps_e3_collection(memory_client) -> None:
    create_eval_collection(
        memory_client, E3_COLLECTION, dim=64, config_hash="e" * 64
    )
    create_eval_collection(
        memory_client,
        COLLECTION,
        dim=64,
        config_hash=DIGEST,
        metadata={"dataset": "rubq2"},
    )
    assert delete_eval_collections(memory_client, name=COLLECTION) == [COLLECTION]
    assert memory_client.collection_exists(COLLECTION) is False
    assert memory_client.collection_exists(E3_COLLECTION) is True


def test_cleanup_rejects_non_canonical_name(memory_client) -> None:
    with pytest.raises(ConfigurationError):
        delete_eval_collections(memory_client, name="rag_eval_rubq_deadbeef")


# --------------------------------------------------------------------------- #
# Индексация: cold / warm / rebuild
# --------------------------------------------------------------------------- #


def test_cold_index_writes_points_and_metadata(memory_client, rubq_stack) -> None:
    _index(memory_client, rubq_stack)
    actual = memory_client.get_collection(COLLECTION)
    assert actual.config.metadata["dataset"] == "rubq2"
    assert actual.config.metadata["subset_sha256"] == SUBSET_SHA
    assert memory_client.count(collection_name=COLLECTION, exact=True).count == 3


def test_warm_gate_returns_zero_and_skips_upsert(memory_client, rubq_stack) -> None:
    _index(memory_client, rubq_stack)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warm = index_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
        )
    assert warm.cold is False
    assert warm.indexed == 0
    assert warm.dense_source == "warm"
    assert memory_client.count(collection_name=COLLECTION, exact=True).count == 3


def test_warm_gate_rejects_other_subset(memory_client, rubq_stack) -> None:
    _index(memory_client, rubq_stack)
    other = _subset(subset_sha256="c" * 64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ConfigurationError, match="--rebuild"):
            index_rubq(
                other,
                stack=rubq_stack,
                client=memory_client,
                collection=COLLECTION,
                config_digest=DIGEST,
                cache_dir=None,
            )


def test_rebuild_reindexes_collection(memory_client, rubq_stack) -> None:
    _index(memory_client, rubq_stack)
    other = _subset(subset_sha256="c" * 64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rebuilt = index_rubq(
            other,
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            rebuild=True,
            cache_dir=None,
        )
    assert rebuilt.cold is True
    assert rebuilt.indexed == 3
    actual = memory_client.get_collection(COLLECTION)
    assert actual.config.metadata["subset_sha256"] == "c" * 64


def test_dense_cache_is_reused(tmp_path: Path, memory_client) -> None:
    settings = _settings()
    cache_dir = tmp_path / "cache"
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
        first = index_rubq(
            _subset(),
            stack=stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=cache_dir,
        )
        assert first.dense_source == "computed"
        assert len(list(cache_dir.glob("rubq_dense_*.npy"))) == 1
        # Тот же кэш после удаления коллекции: vectors берутся из файла.
        delete_eval_collections(memory_client, name=COLLECTION)
        second = index_rubq(
            _subset(),
            stack=stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=cache_dir,
        )
    assert second.dense_source == "cache"


def test_scope_mismatch_is_rejected(memory_client) -> None:
    settings = _settings()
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
    with pytest.raises(ConfigurationError, match="tenant_id"):
        index_rubq(
            _subset(),
            stack=stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
            tenant_id="other",
        )


# --------------------------------------------------------------------------- #
# Retrieval и артефакты
# --------------------------------------------------------------------------- #


def test_run_writes_artifacts_and_rubq_section(
    tmp_path: Path, memory_client, rubq_stack
) -> None:
    from eval.io.jsonl import read_json, read_jsonl

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        index_result = index_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
        )
        result = run_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            filters=_filters(),
            index_result=index_result,
            results_dir=tmp_path / "results",
            run_id="run-1",
        )

    rows = read_jsonl(result.out_dir / "per_query.jsonl")
    assert len(rows) == 2
    assert {row["query_id"] for row in rows} == {"10", "20"}
    assert all("timings" in row for row in rows)
    assert all(
        set(hit) == {"passage_id", "score"}
        for row in rows
        for hit in row["hits"]
    )
    assert read_jsonl(result.out_dir / "failures.jsonl") == ()
    assert (result.out_dir / "metrics.csv").is_file()

    run = read_json(result.out_dir / "run.json")
    assert run["stage"] == "rubq"
    assert run["dataset"] == "rubq2"
    assert "metrics" not in run  # не смешивается с локальными метриками E3
    assert run["peak_rss_mb"] > 0.0  # REQ-23: поле есть во всех run.json
    rubq = run["rubq"]
    assert rubq["collection"] == COLLECTION
    assert rubq["subset_sha256"] == SUBSET_SHA
    assert rubq["passages"] == 3
    assert rubq["queries"] == 2
    assert rubq["usable_queries"] == 2
    assert rubq["indexed"] == 3
    assert rubq["top_k"] == 50
    assert rubq["prefetch"] == 50
    assert rubq["use_rerank"] is False
    assert set(rubq["metrics"]) == {
        "recall@10",
        "recall@50",
        "ndcg@10",
        "mrr@10",
        "hit_rate@50",
    }
    assert set(rubq["ci95"]) == {"recall@10", "ndcg@10", "mrr@10"}
    assert rubq["isolation"]["collection_points_before"] == 3
    assert rubq["isolation"]["collection_points_after"] == 3
    assert rubq["isolation"]["scope"] == {
        "session_id": SESSION,
        "tenant_id": TENANT,
        "space_id": SPACE,
    }


def test_run_cleanup_deletes_only_rubq_collection(
    tmp_path: Path, memory_client, rubq_stack
) -> None:
    from eval.io.jsonl import read_json

    create_eval_collection(
        memory_client, E3_COLLECTION, dim=64, config_hash="e" * 64
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        index_result = index_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
        )
        result = run_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            filters=_filters(),
            index_result=index_result,
            results_dir=tmp_path / "results",
            run_id="run-cleanup",
            cleanup=True,
        )

    assert memory_client.collection_exists(COLLECTION) is False
    assert memory_client.collection_exists(E3_COLLECTION) is True
    run = read_json(result.out_dir / "run.json")
    assert run["cleanup_post_check"]["deleted"] == [COLLECTION]
    assert run["cleanup_post_check"]["collection_exists_after"] is False


def test_run_rejects_prefetch_smaller_than_top_k(
    tmp_path: Path, memory_client, rubq_stack
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        index_result = index_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
        )
    with pytest.raises(EvalConfigError):
        run_rubq(
            _subset(),
            stack=rubq_stack,
            client=memory_client,
            collection=COLLECTION,
            filters=_filters(),
            index_result=index_result,
            results_dir=tmp_path / "results",
            top_k=50,
            prefetch=10,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_parses_rubq_run_flags() -> None:
    from eval.cli import _parser

    args = _parser().parse_args(["rubq", "run", "--rebuild", "--cleanup"])
    assert args.command == "rubq"
    assert args.rubq_command == "run"
    assert args.rebuild is True
    assert args.cleanup is True


# --------------------------------------------------------------------------- #
# E4-T2b: ленивые провайдеры, кэши, guard и стриминг upsert
# --------------------------------------------------------------------------- #


class _ExplodingEmbedding(StubEmbeddingProvider):
    """Dense-провайдер, который обязан не вызываться при полном кэше."""

    def embed(self, text):  # pragma: no cover - должен не вызываться
        raise AssertionError("dense provider must not be used with a full cache")

    def embed_batch(self, texts):  # pragma: no cover - должен не вызываться
        raise AssertionError("dense provider must not be used with a full cache")


class _ExplodingSparse(StubSparseEncoder):
    """Sparse-энкодер, который обязан не вызываться при полном кэше."""

    def encode(self, text):  # pragma: no cover - должен не вызываться
        raise AssertionError("sparse encoder must not be used with a full cache")

    def encode_batch(self, texts):  # pragma: no cover - должен не вызываться
        raise AssertionError("sparse encoder must not be used with a full cache")


class _RecordingSparse(StubSparseEncoder):
    """Записывает входы ``encode_batch``; опционально падает на N-м вызове."""

    def __init__(self, settings, *, fail_after: int | None = None) -> None:
        super().__init__(settings)
        self.calls: list[list[str]] = []
        self.fail_after = fail_after

    def encode_batch(self, texts):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("simulated sparse failure")
        self.calls.append(list(texts))
        return super().encode_batch(texts)


class _SpyStore:
    """Обёртка над хранилищем: фиксирует размеры пачек ``upsert``."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.batches: list[int] = []

    def upsert(self, points):
        self.batches.append(len(points))
        return self.inner.upsert(points)


def test_lazy_providers_defer_construction() -> None:
    from eval.store.stack import LazyEmbeddingProvider, LazySparseEncoder

    settings = _settings()
    dense_built: list[str] = []
    sparse_built: list[str] = []
    dense = LazyEmbeddingProvider(
        settings,
        builder=lambda: (
            dense_built.append("dense"),
            StubEmbeddingProvider(settings),
        )[1],
    )
    sparse = LazySparseEncoder(
        settings,
        builder=lambda: (
            sparse_built.append("sparse"),
            StubSparseEncoder(settings),
        )[1],
    )

    assert dense.dimension == settings.EMBEDDING_DIM
    assert dense.info().loaded is False
    assert dense.loaded is False
    assert sparse.info().loaded is False
    assert sparse.loaded is False
    assert dense_built == [] and sparse_built == []

    dense.embed("alpha")
    sparse.encode("alpha")
    assert dense_built == ["dense"] and sparse_built == ["sparse"]
    assert dense.loaded is True and sparse.loaded is True


def test_dense_cache_complete_does_not_touch_embedding(
    tmp_path: Path, memory_client
) -> None:
    settings = _settings()
    cache_dir = tmp_path / "cache"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        seed_stack = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        first = index_rubq(
            _subset(),
            stack=seed_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=cache_dir,
        )
        assert first.dense_source == "computed"
        delete_eval_collections(memory_client, name=COLLECTION)

        cold_stack = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=_ExplodingEmbedding(settings),
            sparse=StubSparseEncoder(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        second = index_rubq(
            _subset(),
            stack=cold_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=cache_dir,
        )
    assert second.dense_source == "cache"
    assert second.sparse_source == "cache"


def test_sparse_cache_written_and_reused(
    tmp_path: Path, memory_client
) -> None:
    settings = _settings()
    cache_dir = tmp_path / "cache"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        seed_stack = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        first = index_rubq(
            _subset(),
            stack=seed_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=cache_dir,
        )
        assert first.sparse_source == "computed"
        assert len(list(cache_dir.glob("rubq_sparse_*.npz"))) == 1
        assert list(cache_dir.glob("rubq_sparse_*.*.npz")) == []
        delete_eval_collections(memory_client, name=COLLECTION)

        cold_stack = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=_ExplodingSparse(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        second = index_rubq(
            _subset(),
            stack=cold_stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=cache_dir,
        )
    assert second.sparse_source == "cache"


def test_sparse_cache_resumes_from_shards(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from eval.rubq.run import _sparse_cache

    settings = _settings()
    texts = ["alpha beta", "delta epsilon", "zeta eta"]
    passage_ids = ["1", "2", "3"]
    cache_dir = tmp_path / "cache"
    kwargs = dict(
        cache_dir=cache_dir,
        subset_sha256=SUBSET_SHA,
        sparse_revision="",
        model_name="stub",
        max_tokens=512,
        top_terms=256,
        batch_size=1,
    )

    failing = _RecordingSparse(settings, fail_after=1)
    with pytest.raises(RuntimeError, match="simulated"):
        _sparse_cache(SimpleNamespace(sparse=failing), texts, passage_ids, **kwargs)
    assert failing.calls == [["alpha beta"]]

    resumed = _RecordingSparse(settings)
    cache = _sparse_cache(
        SimpleNamespace(sparse=resumed), texts, passage_ids, **kwargs
    )
    assert cache.source == "resumed"
    assert resumed.calls == [["delta epsilon"], ["zeta eta"]]
    assert cache.total == 3
    assert cache.vector(0).indices  # первая строка пришла из шарда
    assert len(list(cache_dir.glob("rubq_sparse_*.npz"))) == 1


def test_memory_guard_trips_before_oom(monkeypatch) -> None:
    import eval.runtime as runtime
    from eval.errors import EvalMemoryError

    monkeypatch.setattr(runtime, "peak_rss_mb", lambda: 8000.0)
    with pytest.raises(EvalMemoryError, match="memory guard"):
        runtime.memory_guard("index/start", limit_mb=7000)
    monkeypatch.setattr(runtime, "peak_rss_mb", lambda: 100.0)
    assert runtime.memory_guard("index/start", limit_mb=7000) == 100.0


def test_upsert_is_streamed_in_batches(memory_client) -> None:
    settings = _settings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            tenant_id=TENANT,
            space_id=SPACE,
        )
        spy = _SpyStore(base.store)
        stack = build_eval_stack(
            settings,
            client=memory_client,
            collection=COLLECTION,
            chunker="rubq",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            store=spy,
            tenant_id=TENANT,
            space_id=SPACE,
        )
        result = index_rubq(
            _subset(),
            stack=stack,
            client=memory_client,
            collection=COLLECTION,
            config_digest=DIGEST,
            cache_dir=None,
            batch_size=2,
        )
    assert result.indexed == 3
    assert spy.batches == [2, 1]
