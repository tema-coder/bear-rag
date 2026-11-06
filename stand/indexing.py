"""Индексация чанков стенда в ``VectorIndex`` (REQ-S6, AC-3).

Функция ``build_index`` идемпотентна: перед upsert удаляются точки того же
документа/версии, поэтому повторный вызов не создаёт дублей, а
``stats.points`` совпадает с числом чанков. Dense-вектор считается по
``text_for_embedding or text`` (правило потребителя), sparse — по ``text``.

Модуль не создаёт клиентов и не ходит в сеть: индекс/провайдеры передаются
вызывающим (стенд — Qdrant + локальные модели, тесты — ``InMemoryVectorIndex``).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from bear.domain.dto import IndexStats, RetrievalScope
from bear.domain.entities import Chunk, CollectionSpec, SparseVector, VectorPoint
from bear.domain.errors import ValidationError
from bear.domain.schema import SCHEMA_VERSION, build_payload
from stand import ui
from stand.export import index_distribution

__all__ = [
    "IndexResult",
    "build_index",
    "clear_index",
    "point_rows",
]


@dataclass(frozen=True, slots=True)
class IndexResult:
    stats: IndexStats
    distribution: Mapping[str, int]
    points: tuple[dict[str, Any], ...]
    written: int
    deleted: int
    duration_ms: float


def point_rows(chunks: Sequence[Chunk]) -> tuple[dict[str, Any], ...]:
    """Таблица точек индекса: одна строка на чанк (point id = chunk id)."""

    rows: list[dict[str, Any]] = []
    for chunk in sorted(chunks, key=lambda item: item.sequence):
        rows.append(
            {
                "point_id": str(chunk.id),
                "sequence": int(chunk.sequence),
                "block_type": chunk.block_type.value,
                "parent_id": chunk.parent_id or "",
                "parent_kind": chunk.parent_kind.value,
                "chunk_order": int(chunk.chunk_order),
                "token_count": int(chunk.token_count),
                "breadcrumb": chunk.breadcrumb or "",
                "text_preview": ui.preview_text(chunk.text, 80),
            }
        )
    return tuple(rows)


def _validate_chunks(chunks: Sequence[Chunk]) -> tuple[UUID, int]:
    document_id = chunks[0].document_id
    version = int(chunks[0].document_version)
    for chunk in chunks:
        if chunk.document_id != document_id:
            raise ValidationError("индексируются чанки разных документов")
        if int(chunk.document_version) != version:
            raise ValidationError("индексируются чанки разных версий документа")
    return document_id, version


def _dense_vectors(values: Sequence[Sequence[float]], expected: int) -> tuple[tuple[float, ...], ...]:
    vectors = tuple(tuple(float(value) for value in vector) for vector in values)
    if len(vectors) != expected:
        raise ValidationError(
            "dense-провайдер вернул другое число векторов, чем чанков"
        )
    return vectors


def _sparse_vectors(values: Sequence[Any], expected: int) -> tuple[SparseVector, ...]:
    vectors = tuple(values)
    if len(vectors) != expected:
        raise ValidationError(
            "sparse-провайдер вернул другое число векторов, чем чанков"
        )
    result: list[SparseVector] = []
    for value in vectors:
        if isinstance(value, SparseVector):
            result.append(value)
        else:
            try:
                result.append(
                    SparseVector(indices=value.indices, values=value.values)
                )
            except (AttributeError, TypeError) as exc:
                raise ValidationError(
                    "sparse-провайдер вернул некорректный вектор"
                ) from exc
    return tuple(result)


async def build_index(
    chunks: Sequence[Chunk],
    *,
    index: Any,
    embedding: Any,
    sparse: Any,
    spec: CollectionSpec,
    scope: RetrievalScope,
    config_hash: str,
    dense_model_id: str,
    sparse_model_id: str,
    filename: str,
    mime_type: str | None = None,
    delete_existing: bool = True,
    created_at: datetime | None = None,
) -> IndexResult:
    """Строит/перестраивает индекс документа; повтор идемпотентен."""

    started = time.perf_counter()
    materialized = tuple(chunks)

    await index.ensure_collection(spec)

    if not materialized:
        stats = await index.stats(scope)
        return IndexResult(
            stats=stats,
            distribution={},
            points=(),
            written=0,
            deleted=0,
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    document_id, version = _validate_chunks(materialized)

    deleted = 0
    if delete_existing:
        deleted = int(await index.delete_by_document(scope, document_id, version))

    passages = tuple(
        chunk.text_for_embedding or chunk.text or "" for chunk in materialized
    )
    dense = _dense_vectors(
        await embedding.embed_batch(list(passages)),
        len(materialized),
    )
    sparse_vectors = _sparse_vectors(
        await sparse.encode_batch([chunk.text or "" for chunk in materialized]),
        len(materialized),
    )

    created = created_at or datetime.now(UTC)
    points: list[VectorPoint] = []
    for chunk, dense_vector, sparse_vector in zip(
        materialized, dense, sparse_vectors, strict=True
    ):
        payload = build_payload(
            chunk,
            tenant_id=scope.tenant_id,
            space_id=scope.space_id,
            filename=filename,
            config_hash=config_hash,
            dense_model_id=dense_model_id,
            sparse_model_id=sparse_model_id,
            mime_type=mime_type,
            created_at=created,
            schema_version=SCHEMA_VERSION,
        )
        points.append(
            VectorPoint(
                id=chunk.id,
                dense=dense_vector,
                sparse=sparse_vector,
                payload=payload,
            )
        )

    written = int(await index.upsert(points))
    stats = await index.stats(scope)
    return IndexResult(
        stats=stats,
        distribution=index_distribution(materialized),
        points=point_rows(materialized),
        written=written,
        deleted=deleted,
        duration_ms=(time.perf_counter() - started) * 1000.0,
    )


async def clear_index(
    index: Any,
    scope: RetrievalScope,
    document_id: UUID,
    version: int | None = None,
) -> int:
    """Удаляет точки документа; коллекция остаётся."""

    return int(await index.delete_by_document(scope, document_id, version))
