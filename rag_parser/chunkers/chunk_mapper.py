"""Маппер внутренний Chunk -> архитектурный Chunk (BEAR).

Применяется ПОСЛЕ чанкинга: берёт список внутренних чанков (с
``text_for_embedding``, ``parent_id``, ``breadcrumb``) и превращает в
постоянные сущности ``Chunk`` для PostgreSQL/Qdrant.

Старый внутренний ``Chunk`` (``core/interfaces.py``) НЕ удаляется и НЕ
меняется — здесь только маппинг в архитектурный тип
(``core/entities.py``).

Импорты (правка 6, 12)
----------------------
Функция подсчёта токенов — существующая ``count_tokens`` из
``chunkers/base.py`` (НЕ своя с нуля). Маркер таблицы —
``internal_chunk.metadata.get("chunk_type") == "table"`` (ставится
гибридным чанкером в ``hybrid.py``).
"""

from __future__ import annotations

import uuid
from uuid import UUID

from rag_parser.chunkers.base import count_tokens
from rag_parser.core.entities import Chunk as ArchitecturalChunk
from rag_parser.core.interfaces import Chunk as InternalChunk


def is_table(internal_chunk: InternalChunk) -> bool:
    """Маркер таблицы во внутреннем чанке.

    ``HybridRagChunker`` ставит ``metadata["chunk_type"] = "table"`` на
    табличные чанки (``hybrid.py``) — это единственный авторитетный
    маркер. Отдельная функция хелпер держит логику в одном месте и
    переиспользуется маппером и тестами.
    """
    return (internal_chunk.metadata or {}).get("chunk_type") == "table"


def map_internal_to_architectural_chunk(
    internal_chunk: InternalChunk,
    document_id: UUID,
    document_version: int,
    sequence: int,
) -> ArchitecturalChunk:
    """Внутренний чанк -> архитектурный ``Chunk`` (BEAR).

    Два текстовых представления (ADR-003, A.2 ТЗ):

    * ``text`` — ``internal_chunk.text`` (исходное представление: абзац /
      Markdown-таблица);
    * ``text_for_embedding`` — ``internal_chunk.text_for_embedding``
      (обогащённое: breadcrumb + natural language для таблиц). ``None``
      остаётся ``None`` — отката на raw НЕТ; правило потребителя:
      ``chunk.text_for_embedding or chunk.text``.

    * ``parent_id`` — ``internal_chunk.parent_id`` (id заголовка, ``"h_1"``)
      либо ``f"doc_{document_id}"`` для чанков без заголовка-родителя
      (группирует «бессемейные» чанки документа в одну логическую группу
      для Parent-Child retrieval).
    * ``token_count`` — ``count_tokens(text)`` по RAW-тексту (существующая
      функция ``chunkers/base.py``).
    * ``metadata``:
        - ``block_type``: ``"table"``/``"text"`` (новая конвенция BEAR;
          отличается от внутреннего ``chunk_type``, но выводится из него);
        - ``parent_id``: для Parent-Child retrieval (см. docs);
        - ``parent_kind``: ``"section"``, если у внутреннего чанка был
          непустой ``parent_id`` (заголовок), иначе ``"document"``.
          ``parent_id`` при этом не меняется: у «бессемейных» чанков он
          остаётся ``f"doc_{document_id}"``;
        - ``breadcrumb``: путь заголовков до чанка;
        - ``chunk_order``: порядок чанка внутри родителя;
        - ``mime_type``: ``None`` (заполняется позже в ingestion pipeline);
        - ``table_representation``: ``"markdown"`` для таблиц, иначе ``None``;
        - ``attachments``: ``[]`` (заглушка).

    Входной ``internal_chunk`` НЕ мутируется (REQ-22): все значения только
    читаются, новый ``metadata``-словарь создаётся целиком.
    """
    text = internal_chunk.text
    text_for_embedding = internal_chunk.text_for_embedding
    raw_parent_id = getattr(internal_chunk, "parent_id", None)
    parent_id = raw_parent_id or f"doc_{document_id}"
    # parent_kind выводится из исходного parent_id: fallback doc_<id> —
    # это документ, а не раздел. Само поле parent_id не меняем (A-1).
    parent_kind = "section" if raw_parent_id else "document"
    block_type = "table" if is_table(internal_chunk) else "text"

    return ArchitecturalChunk(
        id=uuid.uuid4(),
        document_id=document_id,
        document_version=document_version,
        sequence=sequence,
        text=text,
        token_count=count_tokens(text),
        text_for_embedding=text_for_embedding,
        metadata={
            "block_type": block_type,
            "parent_id": parent_id,  # Ключевое поле для Parent-Child retrieval
            "parent_kind": parent_kind,  # "section" | "document" (A-1)
            "breadcrumb": getattr(internal_chunk, "breadcrumb", None),
            "chunk_order": internal_chunk.chunk_order,
            "mime_type": None,  # Заполнится позже в ingestion pipeline
            "table_representation": "markdown" if block_type == "table" else None,
            "attachments": [],  # Заглушка
        },
    )


__all__ = ["is_table", "map_internal_to_architectural_chunk"]
