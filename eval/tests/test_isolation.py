"""Изоляция, ``hnsw_ef`` без override, cleanup и идемпотентность (E3-T5).

Offline-часть работает на ``:memory:`` Qdrant и фейковых клиентах: без весов,
сети и боевых коллекций. Живые проверки включаются только явным
``EVAL_LIVE_QDRANT=1`` и удаляют **только** одноразовую пустую коллекцию
(инцидент E3-T3b: живой тест не должен трогать ``rag_dev`` и боевой
``rag_eval_<hash>``).
"""

from __future__ import annotations

import json
import os
import socket
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from eval.config import EvalConfig, EvalPaths, config_hash
from eval.datasets.chunk import canonical_chunk_id
from eval.harness.retrieval import Query, run_retrieval
from eval.io.jsonl import read_json
from eval.metrics import CorpusIndex
from eval.store.collection import (
    create_eval_collection,
    delete_eval_collections,
    eval_collection_name,
)
from eval.store.index import index_corpus
from eval.store.isolation import (
    collection_counts,
    collection_point_count,
    rag_dev_count,
)
from eval.store.stack import build_eval_stack
from rag_parser.core.config import Settings
from rag_parser.core.entities import Chunk
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

DOC_ONE = "11111111-1111-4111-8111-111111111111"
DOC_TWO = "22222222-2222-4222-8222-222222222222"
QDRANT_HOST = "127.0.0.1"
QDRANT_PORT = 6333

#: ENV-переопределения, при которых ``config_hash`` соответствует stub-стеку.
STUB_ENV = {
    "EMBEDDING_MODEL_NAME": "stub",
    "EMBEDDING_REVISION": "",
    "SPARSE_MODEL_NAME": "stub",
    "SPARSE_REVISION": "",
    "EMBEDDING_DIM": "64",
}


def _canonical(char: str = "a") -> str:
    return "rag_eval_" + char * 64


class _FakeQdrant:
    """Минимальный клиент для offline-проверок cleanup/isolation."""

    def __init__(
        self,
        names: list[str],
        counts: dict[str, int] | None = None,
    ) -> None:
        self.names = list(names)
        self.counts = dict(counts or {})
        self.deleted: list[str] = []

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.names]
        )

    def collection_exists(self, name: str) -> bool:
        return name in self.names

    def count(self, collection_name: str, exact: bool = False):
        return SimpleNamespace(count=self.counts.get(collection_name, 0))

    def delete_collection(self, collection_name: str) -> bool:
        self.deleted.append(collection_name)
        self.names.remove(collection_name)
        return True


class _SpyClient:
    """Spy поверх ``QdrantClient``: записывает kwargs ``query_points``."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.query_calls: list[dict] = []

    def query_points(self, *args, **kwargs):
        self.query_calls.append(dict(kwargs))
        return self.inner.query_points(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _FakeSearch:
    """``SearchService``-заглушка: пустая выдача и валидные тайминги."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, query, filters, *, top_k, prefetch, use_rerank):
        self.calls.append(
            {
                "query": query,
                "filters": filters,
                "top_k": top_k,
                "prefetch": prefetch,
                "use_rerank": use_rerank,
            }
        )
        return SimpleNamespace(
            hits=(),
            timings=SimpleNamespace(
                embedding_ms=1.0,
                sparse_ms=0.5,
                search_ms=1.0,
                rerank_ms=0.0,
                total_ms=2.5,
            ),
        )


# --- Cleanup / isolation helpers -------------------------------------------


def test_cleanup_deletes_only_canonical_names() -> None:
    canonical = _canonical("b")
    fake = _FakeQdrant(
        [canonical, "rag_dev", "rag_eval_deadbeef"],
        counts={canonical: 0, "rag_dev": 11},
    )

    deleted = delete_eval_collections(fake)

    assert deleted == [canonical]
    assert fake.deleted == [canonical]
    assert set(fake.names) == {"rag_dev", "rag_eval_deadbeef"}


def test_rag_dev_count_is_read_only_and_none_when_absent() -> None:
    fake = _FakeQdrant([_canonical("c")], counts={_canonical("c"): 3})

    assert rag_dev_count(fake) is None
    assert collection_point_count(fake, _canonical("c")) == 3
    assert collection_counts(fake) == {_canonical("c"): 3}
    # Снимок ничего не удаляет и не пересоздаёт.
    assert fake.deleted == []
    assert fake.names == [_canonical("c")]


def test_collection_counts_can_be_limited_to_rag_dev() -> None:
    fake = _FakeQdrant(
        [_canonical("d"), "rag_dev"],
        counts={_canonical("d"): 5, "rag_dev": 7},
    )

    assert collection_counts(fake, names=("rag_dev",)) == {"rag_dev": 7}
    assert collection_counts(fake) == {_canonical("d"): 5, "rag_dev": 7}


# --- hnsw_ef: spy-клиент ----------------------------------------------------


def test_search_service_does_not_pass_search_params() -> None:
    """``SearchService.search`` не задаёт ``search_params``/``hnsw_ef``/``exact``.

    Если в прод-пути появится override ``hnsw_ef`` (TECH-8), тест упадёт:
    ``query_points`` получит ``search_params``.
    """
    from qdrant_client import QdrantClient

    digest = "c" * 64
    collection = "rag_eval_" + digest
    settings = Settings(
        EMBEDDING_PROVIDER="stub",
        SPARSE_PROVIDER="stub",
        VECTOR_STORE="memory",
        EMBEDDING_DIM=64,
        QDRANT_COLLECTION=collection,
    )
    inner = QdrantClient(location=":memory:")
    spy = _SpyClient(inner)
    try:
        create_eval_collection(
            spy, collection, dim=64, config_hash=digest
        )
        stack = build_eval_stack(
            settings,
            client=spy,
            collection=collection,
            chunker="recursive",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
        )
        chunk = Chunk(
            id=uuid4(),
            document_id=UUID(DOC_ONE),
            document_version=1,
            sequence=0,
            text="hello",
            token_count=1,
            text_for_embedding="hello",
            metadata={
                "block_type": "text",
                "parent_id": "h_1",
                "breadcrumb": "H",
                "chunk_order": 0,
                "mime_type": "text/plain",
                "table_representation": None,
                "attachments": [],
            },
        )
        stack.index_documents.execute(
            document_id=DOC_ONE,
            chunks=(chunk,),
            session_id="session",
            filename="a.txt",
            mime_type="text/plain",
            document_version=1,
        )

        result = stack.search.search(
            "hello",
            RetrievalFilters.scoped(
                "session",
                str(settings.DEFAULT_TENANT_ID),
                str(settings.DEFAULT_SPACE_ID),
            ),
            top_k=5,
            prefetch=10,
            use_rerank=False,
        )

        assert result.hits
        assert spy.query_calls
        for call in spy.query_calls:
            assert "search_params" not in call
            assert "hnsw_ef" not in call
            assert "exact" not in call
    finally:
        inner.close()


# --- Warm-повтор индексации -------------------------------------------------


def _chunk_record(document_id: str, sequence: int) -> dict:
    return {
        "chunk_id": str(canonical_chunk_id(document_id, "recursive", sequence)),
        "sequence": sequence,
        "text": f"chunk {sequence}",
        "text_for_embedding": f"doc · chunk {sequence}",
        "token_count": 3,
        "parent_id": "h_1",
        "chunk_order": sequence,
        "block_type": "text",
        "breadcrumb": "H",
    }


def _write_corpus(tmp_path: Path):
    datasets = tmp_path / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    config = EvalConfig(
        paths=EvalPaths(
            root=tmp_path / "eval",
            datasets=datasets,
            results=tmp_path / "results",
        )
    )
    documents = [DOC_ONE, DOC_TWO]
    for document_id, count in zip(documents, (2, 3)):
        extracted = datasets / "extracted"
        extracted.mkdir(parents=True, exist_ok=True)
        (extracted / f"{document_id}.meta.json").write_text(
            json.dumps({"document_id": document_id, "status": "ok"}),
            encoding="utf-8",
        )
        chunks_dir = datasets / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        (chunks_dir / f"{document_id}.recursive.json").write_text(
            json.dumps(
                {
                    "document_id": document_id,
                    "chunker": "recursive",
                    "chunks_total": count,
                    "chunks": [
                        _chunk_record(document_id, sequence)
                        for sequence in range(count)
                    ],
                }
            ),
            encoding="utf-8",
        )
    manifest = {
        "schema_version": 1,
        "documents": [
            {
                "document_id": document_id,
                "path": f"{index}.txt",
                "format": "txt",
                "sha256": "0" * 64,
            }
            for index, document_id in enumerate(documents)
        ],
    }
    (datasets / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (datasets / "labels.jsonl").write_text(
        json.dumps(
            {
                "question_id": "q1",
                "document_id": DOC_ONE,
                "parent_ids": ["h_1"],
                "answer_span": "chunk",
                "question": "?",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    digest = config_hash(config, STUB_ENV, chunker="recursive")
    collection = "rag_eval_" + digest
    settings = Settings(
        EMBEDDING_PROVIDER="stub",
        SPARSE_PROVIDER="stub",
        VECTOR_STORE="memory",
        EMBEDDING_DIM=64,
        QDRANT_COLLECTION=collection,
    )
    from qdrant_client import QdrantClient

    client = QdrantClient(location=":memory:")

    class _CountingStore:
        def __init__(self, inner: QdrantVectorStore) -> None:
            self.inner = inner
            self.upserts = 0

        def upsert(self, points):
            self.upserts += 1
            return self.inner.upsert(points)

        def delete(self, filters):
            return self.inner.delete(filters)

    store = _CountingStore(
        QdrantVectorStore(settings, client=client, collection=collection)
    )
    return config, manifest, digest, collection, settings, client, store


def test_warm_index_repeat_has_zero_upserts_and_isolation_fields(
    tmp_path: Path,
) -> None:
    (
        config,
        manifest,
        digest,
        collection,
        settings,
        client,
        store,
    ) = _write_corpus(tmp_path)
    try:
        stack = build_eval_stack(
            settings,
            client=client,
            collection=collection,
            chunker="recursive",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            store=store,
        )
        kwargs = dict(
            config=config,
            chunker="recursive",
            stack=stack,
            client=client,
            collection=collection,
            config_digest=digest,
            manifest=manifest,
            extracted_dir=config.paths.datasets / "extracted",
            chunks_dir=config.paths.datasets / "chunks",
            failures_path=config.paths.datasets / "failures.jsonl",
            results_dir=config.paths.results,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cold = index_corpus(**kwargs, run_id="run-cold")
            warm = index_corpus(**kwargs, run_id="run-warm")

        assert cold.indexed == 5
        assert store.upserts == 2
        assert warm.indexed == 0
        assert warm.cold is False
        assert store.upserts == 2

        run = read_json(warm.out_dir / "run.json")
        assert run["cleanup"] is False
        assert run["ef_construct"] == 100
        assert run["hnsw_ef"] is None
        assert run["hnsw_ef_source"] == "server default"
        assert run["isolation"]["rag_dev_points_before"] is None
        assert run["isolation"]["rag_dev_points_after"] is None
        assert run["isolation"]["rag_dev_unchanged"] is True
        assert run["isolation"]["collection_points_before"] == 5
        assert run["isolation"]["collection_points_after"] == 5
    finally:
        client.close()


def test_index_cleanup_removes_only_eval_collection_and_keeps_artifacts(
    tmp_path: Path,
) -> None:
    (
        config,
        manifest,
        digest,
        collection,
        settings,
        client,
        store,
    ) = _write_corpus(tmp_path)
    try:
        stack = build_eval_stack(
            settings,
            client=client,
            collection=collection,
            chunker="recursive",
            embedding=StubEmbeddingProvider(settings),
            sparse=StubSparseEncoder(settings),
            store=store,
        )
        kwargs = dict(
            config=config,
            chunker="recursive",
            stack=stack,
            client=client,
            collection=collection,
            config_digest=digest,
            manifest=manifest,
            extracted_dir=config.paths.datasets / "extracted",
            chunks_dir=config.paths.datasets / "chunks",
            failures_path=config.paths.datasets / "failures.jsonl",
            results_dir=config.paths.results,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            index_corpus(**kwargs, run_id="run-cold")
            cleaned = index_corpus(
                **kwargs, run_id="run-clean", cleanup=True
            )

        run = read_json(cleaned.out_dir / "run.json")
        assert client.collection_exists(collection) is False
        assert run["cleanup"] is True
        assert run["cleanup_post_check"]["deleted"] == [collection]
        assert run["cleanup_post_check"]["collection_exists_after"] is False
        assert (
            run["cleanup_post_check"]["rag_dev_points_after_cleanup"] is None
        )
        # Каталог прогона не удаляется после cleanup (ограничение E3-T5).
        assert (cleaned.out_dir / "run.json").is_file()
    finally:
        client.close()


# --- Reproducibility / retrieval run.json -----------------------------------


def _retrieval_config(tmp_path: Path) -> EvalConfig:
    datasets = tmp_path / "datasets"
    return EvalConfig(
        paths=EvalPaths(
            root=tmp_path / "eval",
            datasets=datasets,
            results=tmp_path / "results",
        )
    )


def _index_run(collection: str) -> dict:
    return {
        "run_id": "index-run",
        "config_hash": "a" * 64,
        "collection_name": collection,
        "hnsw_ef": None,
        "effective_ef": 100,
        "embedder_model": "stub",
        "collection": {"ef_construct": 100},
        "session_id": "session",
        "tenant_id": "tenant",
        "space_id": "space",
    }


def _run_fake_retrieval(
    config: EvalConfig,
    fake: _FakeQdrant,
    *,
    run_id: str,
    previous_run=None,
    cleanup: bool = False,
    collection: str = _canonical("a"),
):
    search = _FakeSearch()
    stack = SimpleNamespace(
        settings=Settings(
            EMBEDDING_PROVIDER="stub",
            SPARSE_PROVIDER="stub",
            VECTOR_STORE="memory",
            EMBEDDING_DIM=64,
            QDRANT_COLLECTION=collection,
        ),
        store=None,
        embedding=None,
        sparse=None,
        search=search,
    )
    query = Query(
        question_id="q1",
        document_id=DOC_ONE,
        question="?",
        parent_ids=("h_1",),
        question_type="text",
        answer_span="chunk",
    )
    return run_retrieval(
        config,
        chunker="recursive",
        stack=stack,
        queries=(query,),
        modes=("hybrid",),
        corpus_index=CorpusIndex.from_chunks([]),
        index_run=_index_run(collection),
        filters=RetrievalFilters.scoped("session", "tenant", "space"),
        results_dir=config.paths.results,
        collection=collection,
        client=fake,
        cleanup=cleanup,
        previous_run=previous_run,
        run_id=run_id,
    )


def test_retrieval_run_records_isolation_and_no_cleanup(tmp_path: Path) -> None:
    collection = _canonical("a")
    fake = _FakeQdrant(
        [collection, "rag_dev"],
        counts={collection: 5, "rag_dev": 7},
    )
    config = _retrieval_config(tmp_path)

    result = _run_fake_retrieval(config, fake, run_id="run-1")

    run = read_json(result.out_dir / "run.json")
    isolation = run["isolation"]
    assert isolation["rag_dev_points_before"] == 7
    assert isolation["rag_dev_points_after"] == 7
    assert isolation["rag_dev_unchanged"] is True
    assert isolation["collection_points_before"] == 5
    assert isolation["collection_points_after"] == 5
    assert isolation["other_collections_unchanged"] is True
    assert isolation["scope"] == {
        "session_id": "session",
        "tenant_id": "tenant",
        "space_id": "space",
    }
    assert run["cleanup"] is False
    assert "cleanup_post_check" not in run
    assert run["hnsw_ef"] is None
    assert run["ef_construct"] == 100
    assert run["hnsw_ef_source"] == "server default"
    assert run["effective_ef"] == 100
    assert run["reproducibility"] is None
    assert fake.deleted == []


def test_retrieval_repeat_is_reproducible_and_cleanup_is_scoped(
    tmp_path: Path,
) -> None:
    collection = _canonical("a")
    fake = _FakeQdrant(
        [collection, "rag_dev", "rag_eval_deadbeef"],
        counts={collection: 5, "rag_dev": 7, "rag_eval_deadbeef": 2},
    )
    config = _retrieval_config(tmp_path)

    first = _run_fake_retrieval(config, fake, run_id="run-1")
    second = _run_fake_retrieval(
        config, fake, run_id="run-2", previous_run=first.run
    )
    reproducibility = second.run["reproducibility"]
    assert reproducibility["compared_run_id"] == "run-1"
    assert reproducibility["metric_drift_pp"] == 0.0
    assert reproducibility["stub_bitwise_equal"] is True
    assert reproducibility["within_tolerance"] is True

    cleaned = _run_fake_retrieval(
        config, fake, run_id="run-3", cleanup=True
    )
    run = read_json(cleaned.out_dir / "run.json")
    assert fake.deleted == [collection]
    assert collection not in fake.names
    assert "rag_dev" in fake.names
    assert "rag_eval_deadbeef" in fake.names
    assert run["cleanup"] is True
    assert run["cleanup_post_check"]["deleted"] == [collection]
    assert run["cleanup_post_check"]["collection_exists_after"] is False
    assert run["cleanup_post_check"]["rag_dev_points_after_cleanup"] == 7


def test_retrieval_drift_detects_changed_metric(tmp_path: Path) -> None:
    collection = _canonical("a")
    fake = _FakeQdrant([collection], counts={collection: 5})
    config = _retrieval_config(tmp_path)

    first = _run_fake_retrieval(config, fake, run_id="run-1")
    changed = json.loads(json.dumps(first.run))
    changed["metrics"]["retrieval"]["hybrid"]["overall"]["recall@10"] += 0.01

    second = _run_fake_retrieval(
        config, fake, run_id="run-2", previous_run=changed
    )
    reproducibility = second.run["reproducibility"]
    assert reproducibility["metric_drift_pp"] == pytest.approx(1.0)
    assert reproducibility["stub_bitwise_equal"] is False
    assert reproducibility["within_tolerance"] is False


def test_retrieval_cleanup_requires_client(tmp_path: Path) -> None:
    config = _retrieval_config(tmp_path)
    with pytest.raises(Exception, match="cleanup requires"):
        run_retrieval(
            config,
            chunker="recursive",
            stack=SimpleNamespace(search=_FakeSearch()),
            queries=(),
            modes=("hybrid",),
            corpus_index=CorpusIndex.from_chunks([]),
            index_run=_index_run(_canonical("a")),
            filters=RetrievalFilters.scoped("session", "tenant", "space"),
            results_dir=config.paths.results,
            cleanup=True,
        )


def test_chunk_size_change_alters_config_hash() -> None:
    base = EvalConfig(chunk_size=200)
    larger = replace(base, chunk_size=300)

    assert config_hash(base, STUB_ENV, chunker="recursive") != config_hash(
        larger, STUB_ENV, chunker="recursive"
    )
    assert eval_collection_name(
        base, chunker="recursive"
    ) != eval_collection_name(larger, chunker="recursive")


# --- Integration: живой Qdrant ---------------------------------------------


def _qdrant_available() -> bool:
    try:
        with socket.create_connection((QDRANT_HOST, QDRANT_PORT), timeout=1):
            return True
    except OSError:
        return False


def _live_skip_reason() -> str | None:
    if os.environ.get("EVAL_LIVE_QDRANT") != "1":
        return "live Qdrant tests disabled: set EVAL_LIVE_QDRANT=1"
    if not _qdrant_available():
        return f"Qdrant is not running on {QDRANT_HOST}:{QDRANT_PORT}"
    return None


_LIVE_SKIP_REASON = _live_skip_reason()


def _integration_config() -> EvalConfig:
    """Конфиг только для integration-теста: имя не совпадает с боевым."""
    return EvalConfig(chunkers=("integration-test",), chunk_size=64, overlap=8)


def _assert_collection_empty(client, name: str) -> None:
    if not client.collection_exists(name):
        return
    points = int(client.count(collection_name=name, exact=True).count)
    if points > 0:
        raise AssertionError(
            f"refusing to delete non-empty collection {name!r} "
            f"({points} points); check the test collection name"
        )


@pytest.mark.integration
@pytest.mark.skipif(
    _LIVE_SKIP_REASON is not None, reason=_LIVE_SKIP_REASON or ""
)
def test_live_cleanup_removes_only_disposable_collection() -> None:
    """REQ-24/AC-8: cleanup-путь удаляет одноразовую коллекцию, не боевую."""
    from eval.store.client import build_eval_client

    settings = Settings(
        QDRANT_MODE="server",
        QDRANT_URL=f"http://{QDRANT_HOST}:{QDRANT_PORT}",
        QDRANT_TIMEOUT_S=10,
        EMBEDDING_DIM=8,
    )
    client = build_eval_client(settings)
    config = _integration_config()
    name = eval_collection_name(config, chunker="integration-test")
    run_name = eval_collection_name(EvalConfig(), chunker="recursive")
    assert name != run_name, (
        "integration test must not reuse the run collection "
        f"{run_name!r}"
    )
    digest = name[len("rag_eval_"):]

    battle_before = None
    if client.collection_exists(run_name):
        battle_before = int(
            client.count(collection_name=run_name, exact=True).count
        )
    rag_dev_before = rag_dev_count(client)
    try:
        _assert_collection_empty(client, name)
        delete_eval_collections(client, name=name)
        create_eval_collection(
            client, name, dim=8, config_hash=digest
        )
        assert client.collection_exists(name) is True

        # Тот же путь, что и --cleanup в CLI.
        deleted = delete_eval_collections(client, name=name)

        assert deleted == [name]
        assert client.collection_exists(name) is False
        assert rag_dev_count(client) == rag_dev_before
        if battle_before is not None:
            assert client.collection_exists(run_name) is True
            assert (
                int(client.count(collection_name=run_name, exact=True).count)
                == battle_before
            )
    finally:
        try:
            if client.collection_exists(name):
                _assert_collection_empty(client, name)
                client.delete_collection(collection_name=name)
        finally:
            client.close()
