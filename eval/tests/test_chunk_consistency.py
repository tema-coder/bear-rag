"""Сверка артефактов с прямым вызовом чанкера (REQ-2, AC).

``chunk_architectural`` обязан давать ровно то же, что ручная цепочка
``HybridRagChunker.chunk(text)`` + ``map_internal_to_architectural_chunk``:
``text``, ``text_for_embedding``, ``parent_id``, ``chunk_order``,
``token_count`` и число чанков. ``chunk_id`` сравнивается только после
канонизации (B-E7), потому что прод-чанкер выдаёт случайный ``uuid4``.

Синтетический документ проверяется всегда; реальный документ корпуса —
если рядом есть ``eval/datasets/local/extracted/`` (каталог gitignored, в
чистом checkout может отсутствовать).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from uuid import UUID

import pytest

from eval.datasets.chunk import (
    artifact_from_chunks,
    canonical_chunk_id,
    canonicalize_chunks,
)
from rag_parser.chunkers.chunk_mapper import map_internal_to_architectural_chunk
from rag_parser.chunkers.hybrid import HybridRagChunker
from rag_parser.core.entities import ParsedDocument

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_EXTRACTED = REPO_ROOT / "eval" / "datasets" / "local" / "extracted"

SYNTHETIC_MARKDOWN = """# Общий регламент

Вводный абзац с общими положениями и описанием области применения документа.

## Порядок работы

Первый шаг выполняется ответственным сотрудником до начала проверки.

| Параметр | Значение |
|---|---|
| Альфа | 10 |
| Бета | 20 |

## Ответственность

Итоговый контроль возлагается на руководителя подразделения.
"""

CHUNKERS = ("recursive", "token")


def _parsed(markdown: str, document_id: str) -> ParsedDocument:
    return ParsedDocument(
        document_id=UUID(document_id),
        text=markdown,
        blocks=[],
        attachments=[],
        metadata={"format": "md", "source_sha256": "test"},
    )


def _manual_chunks(
    markdown: str, document_id: str, chunker: str
) -> list:
    """Прямой вызов чанкера + маппер (без ``chunk_architectural``)."""
    engine = HybridRagChunker(
        text_strategy=chunker, chunk_size=200, overlap=50
    )
    internal = engine.chunk(markdown, {"source": "document"})
    return [
        map_internal_to_architectural_chunk(
            internal_chunk=chunk,
            document_id=UUID(document_id),
            document_version=1,
            sequence=index,
        )
        for index, chunk in enumerate(internal)
    ]


def _assert_same_chunks(direct: list, manual: list) -> None:
    assert len(direct) == len(manual)
    for got, expected in zip(direct, manual):
        assert got.text == expected.text
        assert got.text_for_embedding == expected.text_for_embedding
        assert got.metadata.get("parent_id") == expected.metadata.get("parent_id")
        assert got.metadata.get("chunk_order") == expected.metadata.get(
            "chunk_order"
        )
        assert got.metadata.get("block_type") == expected.metadata.get("block_type")
        assert got.metadata.get("breadcrumb") == expected.metadata.get("breadcrumb")
        assert got.token_count == expected.token_count


@pytest.mark.parametrize("chunker", CHUNKERS)
def test_architectural_matches_manual_mapping_on_synthetic(chunker: str) -> None:
    document_id = str(uuid.uuid4())
    parsed = _parsed(SYNTHETIC_MARKDOWN, document_id)

    engine = HybridRagChunker(
        text_strategy=chunker, chunk_size=200, overlap=50
    )
    direct = engine.chunk_architectural(parsed, document_version=1)
    manual = _manual_chunks(SYNTHETIC_MARKDOWN, document_id, chunker)

    _assert_same_chunks(direct, manual)
    assert len(direct) > 0


@pytest.mark.parametrize("chunker", CHUNKERS)
def test_artifact_preserves_fields_and_canonicalizes_ids(chunker: str) -> None:
    document_id = str(uuid.uuid4())
    parsed = _parsed(SYNTHETIC_MARKDOWN, document_id)
    engine = HybridRagChunker(
        text_strategy=chunker, chunk_size=200, overlap=50
    )
    direct = engine.chunk_architectural(parsed, document_version=1)
    manual = _manual_chunks(SYNTHETIC_MARKDOWN, document_id, chunker)

    canonical = canonicalize_chunks(
        direct, document_id=document_id, chunker=chunker
    )
    artifact = artifact_from_chunks(
        canonical,
        document_id=document_id,
        document_sha256=hashlib.sha256(
            SYNTHETIC_MARKDOWN.encode("utf-8")
        ).hexdigest(),
        chunker=chunker,
    )

    assert artifact["chunks_total"] == len(manual)
    for index, (record, expected) in enumerate(
        zip(artifact["chunks"], manual)
    ):
        assert record["chunk_id"] == str(
            canonical_chunk_id(document_id, chunker, index)
        )
        assert record["text"] == expected.text
        assert record["text_for_embedding"] == expected.text_for_embedding
        assert record["token_count"] == expected.token_count
        assert record["parent_id"] == expected.metadata.get("parent_id")
        assert record["chunk_order"] == expected.metadata.get("chunk_order")
        assert record["block_type"] == expected.metadata.get("block_type")


def _real_document() -> tuple[str, str, str]:
    """Самый маленький ok-документ корпуса: (id, format, markdown)."""
    if not REAL_EXTRACTED.is_dir():
        pytest.skip("real extracted corpus is not available")
    candidates = []
    for meta_path in REAL_EXTRACTED.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("status") != "ok":
            continue
        markdown_path = REAL_EXTRACTED / f"{meta['document_id']}.md"
        if not markdown_path.is_file():
            continue
        candidates.append((markdown_path.stat().st_size, meta, markdown_path))
    if not candidates:
        pytest.skip("no ok-documents in extracted corpus")
    _, meta, markdown_path = min(candidates, key=lambda item: item[0])
    return (
        str(meta["document_id"]),
        str(meta.get("format") or ""),
        markdown_path.read_text(encoding="utf-8"),
    )


@pytest.mark.parametrize("chunker", CHUNKERS)
def test_architectural_matches_manual_mapping_on_real_document(
    chunker: str,
) -> None:
    document_id, _, markdown = _real_document()
    parsed = _parsed(markdown, document_id)

    engine = HybridRagChunker(
        text_strategy=chunker, chunk_size=200, overlap=50
    )
    direct = engine.chunk_architectural(parsed, document_version=1)
    manual = _manual_chunks(markdown, document_id, chunker)

    _assert_same_chunks(direct, manual)
    assert len(direct) > 0

    canonical = canonicalize_chunks(
        direct, document_id=document_id, chunker=chunker
    )
    artifact = artifact_from_chunks(
        canonical,
        document_id=document_id,
        document_sha256=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        chunker=chunker,
    )
    assert artifact["chunks_total"] == len(manual)
    assert artifact["document_sha256"] == hashlib.sha256(
        markdown.encode("utf-8")
    ).hexdigest()
