"""Идемпотентная индексация стенда на InMemoryVectorIndex (AC-3)."""

from __future__ import annotations

import asyncio
from uuid import uuid4

from bear.domain.entities import CollectionSpec
from bear.domain.enums import ContentBlockType
from bear.infrastructure.models.stubs import StubDenseEmbedding, StubSparseEncoder
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from stand.export import index_distribution
from stand.indexing import build_index, clear_index, point_rows
from stand.services import scope_for


class RecordingEmbedding(StubDenseEmbedding):
    """Запоминает тексты, ушедшие в dense-эмбеддинг."""

    def __init__(self, entry) -> None:
        super().__init__(entry)
        self.texts: list[str] = []

    async def embed_batch(self, texts):
        self.texts = [str(text) for text in texts]
        return await super().embed_batch(texts)


def _spec() -> CollectionSpec:
    return CollectionSpec(
        name="rag_stand_test",
        dense_dimension=64,
        sparse=True,
        distance="Cosine",
        config_hash="a" * 64,
        dense_model_id="dense-ok",
        sparse_model_id="sparse-ok",
    )


def _chunks(chunk_factory, document_id):
    first = chunk_factory(
        1,
        text="Текстовый чанк",
        document_id=document_id,
        text_for_embedding="Раздел > Текстовый чанк",
    )
    second = chunk_factory(
        2,
        text="| a | b |\n|---|---|\n| 1 | 2 |",
        document_id=document_id,
        text_for_embedding="a: 1, b: 2",
        block_type=ContentBlockType.TABLE,
        chunk_order=1,
    )
    return (first, second)


def _build(chunks, *, index, embedding, sparse, scope):
    return asyncio.run(
        build_index(
            chunks,
            index=index,
            embedding=embedding,
            sparse=sparse,
            spec=_spec(),
            scope=scope,
            config_hash="a" * 64,
            dense_model_id="dense-ok",
            sparse_model_id="sparse-ok",
            filename="doc.docx",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    )


def test_indexing_is_idempotent_and_uses_enriched_text(manifest, chunk_factory):
    document_id = uuid4()
    chunks = _chunks(chunk_factory, document_id)
    index = InMemoryVectorIndex("rag_stand_test", _spec())
    embedding = RecordingEmbedding(manifest.get("dense-ok"))
    sparse = StubSparseEncoder(manifest.get("sparse-ok"))
    scope = scope_for(str(uuid4()), tenant_id="stand")

    first = _build(chunks, index=index, embedding=embedding, sparse=sparse, scope=scope)
    assert first.written == len(chunks)
    assert first.deleted == 0
    assert first.stats.points == len(chunks)
    assert first.distribution == {"table": 1, "text": 1}
    assert first.points and first.points[0]["point_id"] == str(chunks[0].id)
    # dense считается по text_for_embedding (правило потребителя)
    assert embedding.texts == [
        chunk.text_for_embedding or chunk.text for chunk in chunks
    ]

    second = _build(chunks, index=index, embedding=embedding, sparse=sparse, scope=scope)
    assert second.stats.points == len(chunks)
    assert second.deleted == len(chunks)
    assert second.written == len(chunks)


def test_clear_index_removes_only_document_points(manifest, chunk_factory):
    document_id = uuid4()
    chunks = _chunks(chunk_factory, document_id)
    index = InMemoryVectorIndex("rag_stand_test", _spec())
    scope = scope_for(str(uuid4()), tenant_id="stand")
    embedding = StubDenseEmbedding(manifest.get("dense-ok"))
    sparse = StubSparseEncoder(manifest.get("sparse-ok"))

    asyncio.run(
        build_index(
            chunks,
            index=index,
            embedding=embedding,
            sparse=sparse,
            spec=_spec(),
            scope=scope,
            config_hash="a" * 64,
            dense_model_id="dense-ok",
            sparse_model_id="sparse-ok",
            filename="doc.docx",
        )
    )
    removed = asyncio.run(clear_index(index, scope, document_id, 1))
    assert removed == len(chunks)
    stats = asyncio.run(index.stats(scope))
    assert stats.points == 0


def test_point_rows_and_distribution_are_stable(chunk_factory):
    document_id = uuid4()
    chunks = _chunks(chunk_factory, document_id)
    rows = point_rows(chunks)
    assert [row["sequence"] for row in rows] == [1, 2]
    assert rows[0]["block_type"] == "text"
    assert rows[1]["block_type"] == "table"
    assert rows[1]["parent_kind"] == "section"
    assert index_distribution(chunks) == {"table": 1, "text": 1}
