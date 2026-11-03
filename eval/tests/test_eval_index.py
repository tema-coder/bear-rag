"""Тесты cold/warm индексации eval-корпуса (E3-T2, REQ-6/11/14, AC-1/2).

Offline: ``:memory:`` Qdrant + stub-провайдеры, без весов и сети. Warm-gate
проверяется на настоящем ``QdrantVectorStore`` со spy-счётчиком ``upsert``:
второй прогон обязан дать ``indexed=0`` и не вызвать запись.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from eval.config import EvalConfig, EvalPaths, config_hash
from eval.datasets.chunk import canonical_chunk_id
from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl
from eval.store.index import index_corpus, load_chunks
from eval.store.stack import build_eval_stack
from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder
from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

DOC_ONE = "11111111-1111-4111-8111-111111111111"
DOC_TWO = "22222222-2222-4222-8222-222222222222"

#: ENV-переопределения, при которых ``config_hash`` соответствует stub-стеку.
STUB_ENV = {
    "EMBEDDING_MODEL_NAME": "stub",
    "EMBEDDING_REVISION": "",
    "SPARSE_MODEL_NAME": "stub",
    "SPARSE_REVISION": "",
    "EMBEDDING_DIM": "64",
}


def _chunk_record(
    document_id: str,
    sequence: int,
    *,
    chunker: str = "recursive",
    block_type: str = "text",
) -> dict:
    return {
        "chunk_id": str(canonical_chunk_id(document_id, chunker, sequence)),
        "sequence": sequence,
        "text": f"chunk {sequence}",
        "text_for_embedding": f"doc · chunk {sequence}",
        "token_count": 3,
        "parent_id": "h_1" if sequence % 2 == 0 else "h_2",
        "chunk_order": sequence,
        "block_type": block_type,
        "breadcrumb": "H",
    }


def _artifact(
    document_id: str,
    count: int,
    *,
    chunker: str = "recursive",
    block_types: dict[int, str] | None = None,
) -> dict:
    records = [
        _chunk_record(
            document_id,
            sequence,
            chunker=chunker,
            block_type=(block_types or {}).get(sequence, "text"),
        )
        for sequence in range(count)
    ]
    return {
        "document_id": document_id,
        "document_sha256": "0" * 64,
        "chunker": chunker,
        "chunk_size": 200,
        "overlap": 50,
        "chunks_total": len(records),
        "chunks": records,
        "chunker_version": 1,
    }


def _write_meta(extracted: Path, document_id: str, *, status: str = "ok") -> None:
    extracted.mkdir(parents=True, exist_ok=True)
    (extracted / f"{document_id}.meta.json").write_text(
        json.dumps(
            {
                "document_id": document_id,
                "status": status,
                "path": "a.txt",
                "format": "txt",
                "markdown_sha256": "0" * 64,
                "error_type": None if status == "ok" else "parse_error",
                "error_message": None if status == "ok" else "boom",
            }
        ),
        encoding="utf-8",
    )


def _write_artifact(
    chunks_dir: Path,
    document_id: str,
    artifact: dict,
    *,
    chunker: str = "recursive",
) -> Path:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    path = chunks_dir / f"{document_id}.{chunker}.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _write_manifest(datasets: Path, document_ids: list[str]) -> dict:
    manifest = {
        "schema_version": 1,
        "documents": [
            {
                "document_id": document_id,
                "path": f"{index}.txt",
                "format": "txt",
                "sha256": "0" * 64,
            }
            for index, document_id in enumerate(document_ids)
        ],
    }
    (datasets / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (datasets / "labels.jsonl").write_text(
        json.dumps(
            {
                "question_id": "q1",
                "document_id": document_ids[0],
                "parent_ids": ["h_1"],
                "answer_span": "chunk",
                "question": "?",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def _config(tmp_path: Path) -> EvalConfig:
    datasets = tmp_path / "datasets"
    return EvalConfig(
        paths=EvalPaths(
            root=tmp_path / "eval",
            datasets=datasets,
            results=tmp_path / "results",
        )
    )


class _CountingStore:
    """Spy поверх ``QdrantVectorStore``: считает вызовы ``upsert``."""

    def __init__(self, inner: QdrantVectorStore) -> None:
        self.inner = inner
        self.upserts = 0
        self.points = 0

    def upsert(self, points):
        self.upserts += 1
        self.points += len(points)
        return self.inner.upsert(points)

    def delete(self, filters):
        return self.inner.delete(filters)


def _stack(settings: Settings, client, collection: str, store):
    return build_eval_stack(
        settings,
        client=client,
        collection=collection,
        chunker="recursive",
        embedding=StubEmbeddingProvider(settings),
        sparse=StubSparseEncoder(settings),
        store=store,
    )


@pytest.fixture()
def corpus(tmp_path: Path):
    """Два ok-документа: 2 и 3 чанка; manifest/labels/meta/chunks на диске."""
    config = _config(tmp_path)
    datasets = config.paths.datasets
    datasets.mkdir(parents=True, exist_ok=True)
    _write_meta(datasets / "extracted", DOC_ONE)
    _write_meta(datasets / "extracted", DOC_TWO)
    _write_artifact(datasets / "chunks", DOC_ONE, _artifact(DOC_ONE, 2))
    _write_artifact(datasets / "chunks", DOC_TWO, _artifact(DOC_TWO, 3))
    manifest = _write_manifest(datasets, [DOC_ONE, DOC_TWO])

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
    counting = _CountingStore(
        QdrantVectorStore(settings, client=client, collection=collection)
    )
    try:
        yield {
            "config": config,
            "manifest": manifest,
            "digest": digest,
            "collection": collection,
            "settings": settings,
            "client": client,
            "store": counting,
        }
    finally:
        client.close()


def _run(corpus, *, run_id: str, rebuild: bool = False):
    data = corpus
    stack = _stack(
        data["settings"], data["client"], data["collection"], data["store"]
    )
    with warnings.catch_warnings():
        # local Qdrant не отдаёт HNSW/payload — verify пропускает их с warning.
        warnings.simplefilter("ignore", RuntimeWarning)
        return index_corpus(
            data["config"],
            chunker="recursive",
            stack=stack,
            client=data["client"],
            collection=data["collection"],
            config_digest=data["digest"],
            manifest=data["manifest"],
            extracted_dir=data["config"].paths.datasets / "extracted",
            chunks_dir=data["config"].paths.datasets / "chunks",
            failures_path=data["config"].paths.datasets / "failures.jsonl",
            results_dir=data["config"].paths.results,
            rebuild=rebuild,
            run_id=run_id,
        )


# --- load_chunks ------------------------------------------------------------


def test_load_chunks_reconstructs_entities_without_rechunking(tmp_path: Path) -> None:
    document_id = DOC_ONE
    artifact = _artifact(
        document_id, 3, block_types={1: "table"}
    )
    path = _write_artifact(tmp_path / "chunks", document_id, artifact)

    chunks = load_chunks(path, document_id, "recursive")

    assert [chunk.sequence for chunk in chunks] == [0, 1, 2]
    assert [str(chunk.id) for chunk in chunks] == [
        record["chunk_id"] for record in artifact["chunks"]
    ]
    assert chunks[1].metadata["block_type"] == "table"
    assert chunks[1].metadata["table_representation"] == "markdown"
    assert chunks[0].metadata["parent_id"] == "h_1"
    assert chunks[1].metadata["parent_id"] == "h_2"
    assert chunks[2].metadata["chunk_order"] == 2
    assert chunks[0].text_for_embedding == "doc · chunk 0"
    assert chunks[0].document_version == 1
    assert chunks[0].document_id == load_chunks(
        tmp_path / "chunks", document_id, "recursive"
    )[0].document_id


def test_load_chunks_rejects_unknown_block_type(tmp_path: Path) -> None:
    artifact = _artifact(DOC_ONE, 1, block_types={0: "image"})
    path = _write_artifact(tmp_path / "chunks", DOC_ONE, artifact)

    with pytest.raises(ConfigurationError, match="block_type"):
        load_chunks(path, DOC_ONE, "recursive")


def test_load_chunks_requires_artifact(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="not found"):
        load_chunks(tmp_path / "chunks", DOC_ONE, "recursive")


# --- cold / warm ------------------------------------------------------------


def test_cold_then_warm_skips_upsert(corpus) -> None:
    cold = _run(corpus, run_id="run-cold")
    assert cold.cold is True
    assert cold.indexed == 5
    assert corpus["store"].upserts == 2  # один upsert на документ
    assert cold.run["chunks_total"] == 5
    assert cold.run["documents_indexed"] == 2
    assert cold.run["session_id"].startswith("eval-")

    warm = _run(corpus, run_id="run-warm")
    assert warm.cold is False
    assert warm.indexed == 0
    assert warm.run["documents_indexed"] == 0
    # Главное AC-2: upsert не вызывался вовсе.
    assert corpus["store"].upserts == 2
    assert corpus["store"].points == 5
    assert warm.run["session_id"] == cold.run["session_id"]

    written = read_json(warm.out_dir / "run.json")
    assert written["cold"] is False
    assert written["indexed"] == 0
    assert written["warm_duration_s"] is not None
    assert written["cold_duration_s"] is None


def test_rebuild_index_deletes_and_reindexes(corpus) -> None:
    _run(corpus, run_id="run-cold")
    assert corpus["store"].upserts == 2

    rebuilt = _run(corpus, run_id="run-rebuild", rebuild=True)

    assert rebuilt.cold is True
    assert rebuilt.indexed == 5
    assert corpus["store"].upserts == 4
    assert rebuilt.collection.points_count == 5


def test_broken_document_goes_to_failures_and_run_continues(
    corpus,
) -> None:
    # Битый артефакт второго документа: JSON не читается.
    broken = corpus["config"].paths.datasets / "chunks" / f"{DOC_TWO}.recursive.json"
    broken.write_text("{not json", encoding="utf-8")

    result = _run(corpus, run_id="run-broken")

    assert result.indexed == 2  # первый документ проиндексирован
    assert result.collection.points_count == 2
    failures = read_jsonl(
        corpus["config"].paths.datasets / "failures.jsonl"
    )
    assert any(
        row["document_id"] == DOC_TWO and row["stage"] == "index"
        for row in failures
    )
    assert result.run["failed_documents"] == [DOC_TWO]


def test_failed_extraction_document_is_skipped(tmp_path: Path) -> None:
    config = _config(tmp_path)
    datasets = config.paths.datasets
    datasets.mkdir(parents=True, exist_ok=True)
    _write_meta(datasets / "extracted", DOC_ONE)
    _write_meta(datasets / "extracted", DOC_TWO, status="failed")
    _write_artifact(datasets / "chunks", DOC_ONE, _artifact(DOC_ONE, 2))
    manifest = _write_manifest(datasets, [DOC_ONE, DOC_TWO])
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
    store = _CountingStore(
        QdrantVectorStore(settings, client=client, collection=collection)
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = index_corpus(
                config,
                chunker="recursive",
                stack=_stack(settings, client, collection, store),
                client=client,
                collection=collection,
                config_digest=digest,
                manifest=manifest,
                extracted_dir=datasets / "extracted",
                chunks_dir=datasets / "chunks",
                failures_path=datasets / "failures.jsonl",
                results_dir=config.paths.results,
                run_id="run-failed-doc",
            )
        assert result.indexed == 2
        assert result.run["failed_documents"] == [DOC_TWO]
        assert store.upserts == 1
    finally:
        client.close()


# --- run.json ---------------------------------------------------------------


def test_run_json_has_required_fields_and_is_finite(corpus) -> None:
    result = _run(corpus, run_id="run-schema")
    run = read_json(result.out_dir / "run.json")

    required = {
        "run_id",
        "config_hash",
        "chunker",
        "chunk_size",
        "overlap",
        "collection_name",
        "cold",
        "cold_duration_s",
        "documents_indexed",
        "chunks_total",
        "indexed",
        "failed_documents",
        "versions",
        "qdrant_server_version",
        "collection",
        "embedding_device",
        "embedding_dtype",
        "sparse_device",
        "embedder_model",
        "embedder_revision",
        "sparse_model",
        "sparse_revision",
        "embedding_dim",
        "peak_rss_mb",
        "hnsw_ef",
        "effective_ef",
        "seed",
        "manifest_sha256",
        "labels_sha256",
        "session_id",
        "tenant_id",
        "space_id",
    }
    assert required <= set(run)
    assert "created_at" in run["collection"]
    assert run["hnsw_ef"] is None
    assert run["effective_ef"] >= 100
    assert run["embedding_dim"] == 64
    assert run["cold"] is True
    assert run["indexed"] == 5
    assert run["manifest_sha256"] is not None
    assert run["labels_sha256"] is not None
    # allow_nan=False: артефакт не содержит NaN/Inf.
    json.dumps(run, allow_nan=False)


def test_collection_name_must_match_config_hash(corpus) -> None:
    data = corpus
    stack = _stack(
        data["settings"], data["client"], data["collection"], data["store"]
    )
    with pytest.raises(ConfigurationError, match="does not match"):
        index_corpus(
            data["config"],
            chunker="recursive",
            stack=stack,
            client=data["client"],
            collection="rag_eval_" + "a" * 64,
            config_digest=data["digest"],
            manifest=data["manifest"],
            extracted_dir=data["config"].paths.datasets / "extracted",
            chunks_dir=data["config"].paths.datasets / "chunks",
            failures_path=data["config"].paths.datasets / "failures.jsonl",
            results_dir=data["config"].paths.results,
        )
