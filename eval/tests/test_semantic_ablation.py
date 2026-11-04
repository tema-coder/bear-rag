"""Semantic-абляция E5-T2: адаптер, маппинг оффсетов, ``run.json`` (REQ-20).

Все тесты offline: stub-эмбеддер той же размерности, ``:memory:``-хранилище
не нужен. Тексты документов в отчёт/логи не попадают; проверяются только
структуры, идентификаторы и счётчики.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.datasets.chunk import canonical_chunk_id
from eval.errors import EvalConfigError, EvalDataError
from eval.harness.semantic import (
    SEMANTIC_CHUNK_SIZE,
    SEMANTIC_CHUNKER,
    SEMANTIC_CHUNKER_VERSION,
    SEMANTIC_OVERLAP,
    CachingEmbeddings,
    SemanticChunking,
    SemanticDocument,
    _map_raw_chunks,
    build_semantic_run,
    chunker_params,
    chunker_params_digest,
    render_semantic_report,
    select_documents,
    semantic_chunks,
)
from rag_parser.chunkers.base import count_tokens
from rag_parser.chunkers.chonkie_embeddings import ChonkieEmbeddingAdapter
from rag_parser.core.config import Settings
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider

DOC = "11111111-1111-4111-8111-111111111111"
MARKDOWN = """# Alpha

Первое предложение про альфу. Второе предложение про альфу. Третье предложение про альфу. Четвёртое предложение про альфу.

## Beta

Первое предложение про бету. Второе предложение про бету. Третье предложение про бету. Четвёртое предложение про бету.
"""


def _embeddings(dimension: int = 32) -> CachingEmbeddings:
    settings = Settings(EMBEDDING_PROVIDER="stub", EMBEDDING_DIM=dimension)
    return CachingEmbeddings(
        ChonkieEmbeddingAdapter(StubEmbeddingProvider(settings))
    )


def test_adapter_returns_provider_vectors() -> None:
    embeddings = _embeddings(48)
    vector = embeddings.embed("a text")
    assert vector.shape == (48,)
    assert vector.dtype.name == "float32"
    batch = embeddings.embed_batch(["one", "two", "one"])
    assert [item.shape for item in batch] == [(48,), (48,), (48,)]
    # Кэш: три запроса, но уникальных текстов два.
    assert embeddings.texts_requested == 4
    assert embeddings.texts_embedded == 3
    assert embeddings.get_tokenizer() is not None


def test_semantic_chunks_are_deterministic_and_canonical() -> None:
    embeddings = _embeddings()
    first = semantic_chunks(
        MARKDOWN, document_id=DOC, embeddings=embeddings, chunk_size=12
    )
    second = semantic_chunks(
        MARKDOWN, document_id=DOC, embeddings=embeddings, chunk_size=12
    )
    assert [(c.sequence, c.text, c.token_count) for c in first] == [
        (c.sequence, c.text, c.token_count) for c in second
    ]
    assert [c.sequence for c in first] == list(range(len(first)))
    for chunk in first:
        assert chunk.id == canonical_chunk_id(DOC, SEMANTIC_CHUNKER, chunk.sequence)
        # token_count пересчитан BPE, а не взят из суммы chonkie.
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.metadata["parent_id"] in {"h_1", "h_2"}
        assert chunk.metadata["block_type"] in {"text", "table"}


def test_parent_id_and_breadcrumb_from_headers() -> None:
    text = "# Alpha\n\nA text.\n\n## Beta\n\nB text."
    beta = text.index("## Beta")
    raw = [
        SimpleNamespace(
            text="# Alpha", start_index=0, end_index=len("# Alpha")
        ),
        SimpleNamespace(
            text="A text.", start_index=text.index("A text."), end_index=text.index("A text.") + len("A text.")
        ),
        SimpleNamespace(text="## Beta", start_index=beta, end_index=beta + len("## Beta")),
        SimpleNamespace(
            text="B text.", start_index=text.index("B text."), end_index=text.index("B text.") + len("B text.")
        ),
    ]
    chunks, cross_parent = _map_raw_chunks(
        raw,
        text=text,
        document_id=DOC,
        chunker=SEMANTIC_CHUNKER,
        document_version=1,
    )
    assert cross_parent == 0
    assert [c.metadata["parent_id"] for c in chunks] == [
        "h_1",
        "h_1",
        "h_2",
        "h_2",
    ]
    assert chunks[0].metadata["breadcrumb"] is None
    assert chunks[1].metadata["breadcrumb"] == "Alpha"
    # Чанк-заголовок в свою крошку не входит (как в HybridRagChunker).
    assert chunks[2].metadata["breadcrumb"] == "Alpha"
    assert chunks[3].metadata["breadcrumb"] == "Alpha > Beta"
    assert [c.metadata["chunk_order"] for c in chunks] == [0, 1, 0, 1]
    assert all(c.id == canonical_chunk_id(DOC, SEMANTIC_CHUNKER, i) for i, c in enumerate(chunks))


def test_empty_document_raises() -> None:
    with pytest.raises(EvalDataError):
        semantic_chunks("   \n", document_id=DOC, embeddings=_embeddings())


def test_unsupported_chunker_version_raises() -> None:
    with pytest.raises(EvalConfigError):
        semantic_chunks(
            MARKDOWN,
            document_id=DOC,
            embeddings=_embeddings(),
            chunker_version=1,
        )


def _semantic_chunking() -> SemanticChunking:
    return SemanticChunking(
        chunks_total=7,
        mean_tokens=12.5,
        max_tokens=44,
        over_cap=1,
        cross_parent=2,
        boundary_texts_total=120,
        embedding_vectors_total=80,
        duration_s=1.5,
        warm_skipped=0,
        written=1,
        documents=(
            {
                "document_id": DOC,
                "format": "pdf",
                "chunks_total": 7,
                "tokens_total": 88,
                "headers": 2,
                "warm_skipped": False,
            },
        ),
        failures=(),
        determinism={"repeats": 2, "identical": True},
    )


def test_run_payload_has_required_fields() -> None:
    document = SemanticDocument(
        document_id=DOC,
        format="pdf",
        recursive_chunks=9,
        tokens=120,
        headers=2,
        document_sha256="0" * 64,
    )
    params = chunker_params()
    index_run = {
        "run_id": "index",
        "documents_indexed": 1,
        "session_id": "eval-x",
        "tenant_id": "t",
        "space_id": "s",
        "embedder_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedder_revision": "abc",
        "embedding_device": "cuda",
        "embedding_dtype": "float16",
        "cold": True,
        "cold_duration_s": 10.0,
        "indexed": 7,
        "collection": {"points_count": 7},
    }
    retrieval_run = {
        "run_id": "retrieval",
        "queries_total": 5,
        "queries_failed": 0,
        "per_query_rows": 10,
        "modes": ["dense_only"],
        "metrics": {
            "retrieval": {
                "dense_only": {
                    "overall": {
                        "recall@10": 0.8,
                        "ndcg@10": 0.7,
                        "mrr@10": 0.6,
                    }
                }
            }
        },
        "latency": {"dense_only": {"total_p95_ms": 12.0}},
    }
    run = build_semantic_run(
        run_id="20261104T000000Z-aaaaaaaa",
        started_at=datetime(2026, 11, 4, tzinfo=timezone.utc),
        duration_s=42.0,
        seed=42,
        limit=5,
        documents=(document,),
        chunking=_semantic_chunking(),
        params=params,
        config_digest="a" * 64,
        collection="rag_eval_" + "a" * 64,
        index_run=index_run,
        retrieval_run=retrieval_run,
        settings=SimpleNamespace(EMBEDDING_BATCH_SIZE=16),
        failures_total=0,
    )
    assert run["chunker"] == "semantic"
    assert run["chunker_version"] == 2
    assert run["chunk_size"] == 200
    assert run["overlap"] == 0
    assert run["chunker_params"]["threshold"] == 0.5
    assert run["chunker_params"]["threshold_semantics"] == "percentile_of_local_minima"
    assert run["chunker_params"]["similarity_window"] == 3
    assert run["chunker_params"]["min_sentences_per_chunk"] == 2
    assert run["chunker_params_sha256"] == chunker_params_digest(params)
    assert run["embedder_model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert run["documents"] == [DOC]
    assert run["collection_name"].startswith("rag_eval_")
    assert run["not_prod_path"]
    assert run["metrics"]["retrieval"]["dense_only"]["overall"]["recall@10"] == 0.8

    report = render_semantic_report(run)
    assert "semantic" in report
    assert "recall@10" in report and "ndcg@10" in report and "mrr@10" in report
    assert "не прод-конфиг" in report


# --------------------------------------------------------------------------- #
# Выбор документов
# --------------------------------------------------------------------------- #
def _label(document_id: str, index: int) -> dict[str, object]:
    return {
        "question_id": f"q{index}",
        "document_id": document_id,
        "parent_ids": ["h_1"],
        "question": f"question {index}?",
        "answer_span": "answer",
        "question_type": "text",
        "source_sha256": "0" * 64,
        "labeler_model": "m",
        "judge_model": "m",
        "judge_verdict": "accept",
        "prompt_hash": "h",
        "created_at": "2026-11-04T00:00:00+00:00",
    }


def _write_corpus(root: Path) -> dict[str, object]:
    extracted = root / "extracted"
    chunks = root / "chunks"
    extracted.mkdir(parents=True)
    chunks.mkdir(parents=True)
    specs = [
        ("11111111-1111-4111-8111-111111111111", "pdf", 100),
        ("22222222-2222-4222-8222-222222222222", "docx", 90),
        ("33333333-3333-4333-8333-333333333333", "html", 80),
        ("44444444-4444-4444-8444-444444444444", "md", 70),
        ("55555555-5555-4555-8555-555555555555", "txt", 60),
        ("66666666-6666-4666-8666-666666666666", "xml", 50),
    ]
    manifest_documents = []
    labels = []
    for index, (document_id, format_name, tokens) in enumerate(specs):
        text = (
            f"# Header {index}\n\n"
            + " ".join(f"phrase {index} sentence {n}." for n in range(tokens))
        )
        (extracted / f"{document_id}.md").write_text(text, encoding="utf-8")
        artifact = {
            "document_id": document_id,
            "chunker": "recursive",
            "chunks": [
                {"token_count": tokens, "sequence": 0},
                {"token_count": tokens, "sequence": 1},
            ],
            "chunks_total": 2,
        }
        (chunks / f"{document_id}.recursive.json").write_text(
            json.dumps(artifact), encoding="utf-8"
        )
        manifest_documents.append(
            {
                "document_id": document_id,
                "format": format_name,
                "path": f"file{index}.{format_name}",
            }
        )
        labels.append(_label(document_id, index))
    # Точный дубль Markdown в другом формате: в абляцию он попасть не должен.
    duplicate_id = "77777777-7777-4777-8777-777777777777"
    first_id = specs[0][0]
    (extracted / f"{duplicate_id}.md").write_text(
        (extracted / f"{first_id}.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (chunks / f"{duplicate_id}.recursive.json").write_text(
        json.dumps(
            {
                "document_id": duplicate_id,
                "chunker": "recursive",
                "chunks": [{"token_count": 100, "sequence": 0}],
                "chunks_total": 1,
            }
        ),
        encoding="utf-8",
    )
    manifest_documents.append(
        {"document_id": duplicate_id, "format": "odt", "path": "dup.odt"}
    )
    labels.append(_label(duplicate_id, 99))
    manifest = {"schema_version": 1, "documents": manifest_documents}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "labels.jsonl").write_text(
        "\n".join(json.dumps(row) for row in labels) + "\n", encoding="utf-8"
    )
    return manifest


def test_document_selection_is_deterministic_and_distinct(tmp_path: Path) -> None:
    manifest = _write_corpus(tmp_path)
    labels = tmp_path / "labels.jsonl"
    first = select_documents(tmp_path, manifest, labels, limit=5, seed=42)
    second = select_documents(tmp_path, manifest, labels, limit=5, seed=42)
    assert [item.document_id for item in first] == [
        item.document_id for item in second
    ]
    assert len(first) == 5
    assert len({item.format for item in first}) == 5
    assert len({item.document_sha256 for item in first}) == 5
    assert all(item.headers >= 1 for item in first)


def test_run_payload_cache_digest_is_stable() -> None:
    assert chunker_params_digest(chunker_params()) == chunker_params_digest(
        chunker_params()
    )
    assert SEMANTIC_CHUNK_SIZE == 200
    assert SEMANTIC_OVERLAP == 0
    assert SEMANTIC_CHUNKER_VERSION == 2
