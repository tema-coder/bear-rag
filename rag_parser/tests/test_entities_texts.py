"""Тесты двух текстовых представлений чанка (ADR-003, A.2 ТЗ).

``entities.Chunk`` хранит:

* ``text`` — исходное представление (абзац / Markdown-таблица);
* ``text_for_embedding`` — обогащённое (breadcrumb + natural language),
  ``None`` если обогащения нет (без отката на raw).

Покрывает AC coder-I1-T2: маппинг, ``None`` без fallback, ``token_count``
по RAW-тексту, immutability входа (REQ-22) и API-ключ
``text_for_embedding``.
"""

from __future__ import annotations

import dataclasses
from uuid import UUID, uuid4

from rag_parser.api.schemas import ArchitecturalChunkResponse
from rag_parser.chunkers.base import count_tokens
from rag_parser.chunkers.chunk_mapper import map_internal_to_architectural_chunk
from rag_parser.core.interfaces import Chunk as InternalChunk


def _internal_chunk(
    text: str = "| a | b |",
    *,
    text_for_embedding: str | None = None,
    chunk_order: int = 0,
) -> InternalChunk:
    """Внутренний чанк с полями, как ставит HybridRagChunker."""
    return InternalChunk(
        index=0,
        text=text,
        tokens=len(text.split()),
        source="test.docx",
        metadata={"chunk_type": "table", "chunk_order": chunk_order},
        text_for_embedding=text_for_embedding,
        breadcrumb="h",
        parent_id="h_1",
        chunk_order=chunk_order,
    )


class TestTwoTexts:
    """AC 1-3: ``text`` = raw, ``text_for_embedding`` = enriched."""

    def test_raw_and_enriched_are_mapped_separately(self):
        """AC1: оба представления и chunk_order переносятся без искажений."""
        internal = _internal_chunk(
            text="| a | b |",
            text_for_embedding="[h] A: a, B: b",
            chunk_order=7,
        )
        ac = map_internal_to_architectural_chunk(internal, uuid4(), 1, 0)

        assert ac.text == "| a | b |"
        assert ac.text_for_embedding == "[h] A: a, B: b"
        assert ac.metadata["chunk_order"] == 7

    def test_none_text_for_embedding_stays_none(self):
        """AC2: нет обогащения — None, никакого отката на raw."""
        internal = _internal_chunk(text="| a | b |", text_for_embedding=None)
        ac = map_internal_to_architectural_chunk(internal, uuid4(), 1, 0)

        assert ac.text == "| a | b |"
        assert ac.text_for_embedding is None

    def test_token_count_is_raw_text_tokens(self):
        """AC3: token_count по raw text, а не по обогащённому."""
        raw = "короткий"
        enriched = "[h] очень длинное обогащённое представление таблицы"
        internal = _internal_chunk(text=raw, text_for_embedding=enriched)
        ac = map_internal_to_architectural_chunk(internal, uuid4(), 1, 0)

        assert ac.token_count == count_tokens(raw)
        assert count_tokens(raw) != count_tokens(enriched)
        assert ac.token_count != count_tokens(enriched)

    def test_response_schema_exposes_both_texts(self):
        """AC5 (unit-часть): схема несёт text и text_for_embedding."""
        ac = map_internal_to_architectural_chunk(
            _internal_chunk(text_for_embedding="[h] A: a, B: b"), uuid4(), 1, 0
        )
        resp = ArchitecturalChunkResponse(
            id=str(ac.id),
            document_id=str(ac.document_id),
            document_version=ac.document_version,
            sequence=ac.sequence,
            text=ac.text,
            token_count=ac.token_count,
            text_for_embedding=ac.text_for_embedding,
            metadata=ac.metadata,
        )
        assert resp.text == "| a | b |"
        assert resp.text_for_embedding == "[h] A: a, B: b"


class TestImmutability:
    """AC4 (REQ-22): входной чанк и список чанков не мутируются."""

    def test_internal_chunk_unchanged_after_mapping(self):
        internal = _internal_chunk(
            text="| a | b |", text_for_embedding="[h] A: a, B: b", chunk_order=2
        )
        before = dataclasses.asdict(internal)
        chunks = [internal]
        chunks_before = list(chunks)

        map_internal_to_architectural_chunk(internal, uuid4(), 1, 0)

        assert dataclasses.asdict(internal) == before
        assert chunks == chunks_before
        assert len(chunks) == 1


class TestApiResponse:
    """AC5: API-ответ содержит ключ ``text_for_embedding``."""

    def test_architectural_chunks_have_text_for_embedding_key(self, tmp_path):
        import docx
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from rag_parser.api.routes import router

        document = docx.Document()
        document.add_paragraph("Тестовый абзац документа.")
        source = tmp_path / "texts.docx"
        document.save(source)

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        with open(source, "rb") as f:
            response = client.post(
                "/api/parse",
                files={"file": ("texts.docx", f, "application/octet-stream")},
                data={"chunking_type": "fixed", "chunk_size": "200", "overlap": "0"},
            )
        assert response.status_code == 200, response.text
        arch = response.json()["architectural_chunks"]
        assert arch is not None and len(arch) >= 1
        first = arch[0]
        assert "text_for_embedding" in first
        # значение либо строка, либо null — но ключ присутствует
        assert first["text_for_embedding"] is None or isinstance(
            first["text_for_embedding"], str
        )
        UUID(first["id"])
