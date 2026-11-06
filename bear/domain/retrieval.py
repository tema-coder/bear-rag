"""Чистые функции retrieval-контура: RRF, sanitize, dedupe, config_hash.

Модуль не выполняет I/O и не импортирует инфраструктуру. Его функции
используются и стендом, и прод-сервисом поиска, поэтому они обязаны быть
детерминированными и не мутировать входные объекты (AGENTS п.7).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from typing import Any
from uuid import UUID

from bear.domain.dto import BranchHit, FusedHit, MatchedChild, ParentResult
from bear.domain.enums import ParentKind
from bear.domain.errors import ConfigurationError, ValidationError

__all__ = [
    "PARENT_MAX_CHARS",
    "RRF_K",
    "config_hash",
    "dedupe_parents",
    "fuse_rrf",
    "sanitize_score",
]

RRF_K = 60
"""Константа сглаживания RRF из ТЗ (REQ-R2)."""

PARENT_MAX_CHARS = 6000
"""Лимит текста родителя при parent assembly (REQ-R6)."""

_TEXT_PREVIEW_CHARS = 300


def sanitize_score(value: float | None) -> float | None:
    """Нормализует скор для JSON: ``nan``/``inf`` → ``0.0``, ``None`` → ``None``.

    REQ-R4: ``json.dumps(..., allow_nan=False)`` не должен падать из-за
    скоров, пришедших из модели или векторного хранилища.
    """

    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _best_by_chunk(hits: Sequence[BranchHit]) -> dict[str, BranchHit]:
    """Оставляет лучший (минимальный ранг) хит на каждый chunk_id."""

    best: dict[str, BranchHit] = {}
    for hit in hits:
        if hit.rank < 1:
            raise ValidationError(
                f"BranchHit.rank must be >= 1, got {hit.rank} for {hit.chunk_id!r}"
            )
        current = best.get(hit.chunk_id)
        if current is None or hit.rank < current.rank:
            best[hit.chunk_id] = hit
    return best


def _payload_parent_kind(payload: Mapping[str, Any]) -> ParentKind:
    """Достаёт parent_kind из payload, неизвестное значение → ``none``."""

    value = payload.get("parent_kind", ParentKind.NONE)
    if isinstance(value, ParentKind):
        return value
    try:
        return ParentKind(str(value))
    except (TypeError, ValueError):
        return ParentKind.NONE


def _payload_parent_id(payload: Mapping[str, Any]) -> str | None:
    value = payload.get("parent_id")
    return None if value is None else str(value)


def _payload_text(payload: Mapping[str, Any]) -> str:
    value = payload.get("text")
    return value if isinstance(value, str) else ""


def _payload_text_preview(payload: Mapping[str, Any]) -> str:
    value = payload.get("text_preview")
    if isinstance(value, str):
        return value[:_TEXT_PREVIEW_CHARS]
    return _payload_text(payload)[:_TEXT_PREVIEW_CHARS]


def _payload_uuid(payload: Mapping[str, Any], key: str) -> UUID | None:
    value = payload.get(key)
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            return None
    return None


def _payload_int(payload: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = payload.get(key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def fuse_rrf(
    dense_hits: Sequence[BranchHit],
    sparse_hits: Sequence[BranchHit],
    *,
    k: int = RRF_K,
) -> tuple[FusedHit, ...]:
    """Сливает ветки dense/sparse по формуле ``Σ 1/(k + rank)``.

    ``rank`` в ``BranchHit`` начинается с 1; отсутствие чанка в ветке даёт
    вклад 0. Результат отсортирован по ``rrf_score`` desc, тай-брейк —
    ``chunk_id`` asc. Входные списки и payload-словари не изменяются.
    """

    if k < 0:
        raise ValidationError(f"RRF k must be >= 0, got {k}")

    dense = _best_by_chunk(dense_hits)
    sparse = _best_by_chunk(sparse_hits)

    fused: list[FusedHit] = []
    for chunk_id in sorted(set(dense) | set(sparse)):
        dense_hit = dense.get(chunk_id)
        sparse_hit = sparse.get(chunk_id)
        payload: Mapping[str, Any] = (
            dense_hit.payload if dense_hit is not None else sparse_hit.payload  # type: ignore[union-attr]
        )

        rrf_score = 0.0
        if dense_hit is not None:
            rrf_score += 1.0 / (k + dense_hit.rank)
        if sparse_hit is not None:
            rrf_score += 1.0 / (k + sparse_hit.rank)

        fused.append(
            FusedHit(
                chunk_id=chunk_id,
                rrf_score=rrf_score,
                dense_score=(
                    sanitize_score(dense_hit.score) if dense_hit is not None else None
                ),
                sparse_score=(
                    sanitize_score(sparse_hit.score) if sparse_hit is not None else None
                ),
                dense_rank=dense_hit.rank if dense_hit is not None else None,
                sparse_rank=sparse_hit.rank if sparse_hit is not None else None,
                parent_id=_payload_parent_id(payload),
                parent_kind=_payload_parent_kind(payload),
                text_preview=_payload_text_preview(payload),
                document_id=_payload_uuid(payload, "document_id"),
                document_version=(
                    _payload_int(payload, "document_version")
                    if "document_version" in payload
                    else None
                ),
                chunk_order=_payload_int(payload, "chunk_order"),
                text=_payload_text(payload),
            )
        )

    fused.sort(key=lambda hit: (-hit.rrf_score, hit.chunk_id))
    return tuple(fused)


def _parent_key(result: ParentResult) -> tuple[Any, ...]:
    """Ключ дедупликации родителя (REQ-R7).

    ``section`` — ``(document_id, version, parent_id)``; ``document``/``none`` —
    ``(document_id, version, chunk_id)``: leaf-родитель не схлопывается.
    """

    if result.parent_kind == ParentKind.SECTION and result.parent_id:
        return (
            result.document_id,
            result.document_version,
            "section",
            result.parent_id,
        )
    leaf_id = result.chunk_id or result.parent_id
    if not leaf_id:
        raise ValidationError(
            "ParentResult requires parent_id or chunk_id for deduplication"
        )
    return (result.document_id, result.document_version, "leaf", leaf_id)


def _score(value: float | None) -> float:
    return sanitize_score(value) or 0.0


def _max_optional(left: float | None, right: float | None) -> float | None:
    left = sanitize_score(left)
    right = sanitize_score(right)
    if left is None:
        return right
    if right is None:
        return left
    return max(left, right)


def _merge_children(
    left: tuple[MatchedChild, ...],
    right: tuple[MatchedChild, ...],
) -> tuple[MatchedChild, ...]:
    """Объединяет matched_children по chunk_id, сохраняя порядок первого появления."""

    merged: list[MatchedChild] = []
    positions: dict[str, int] = {}
    for child in (*left, *right):
        position = positions.get(child.chunk_id)
        if position is None:
            positions[child.chunk_id] = len(merged)
            merged.append(
                MatchedChild(
                    chunk_id=child.chunk_id,
                    rerank_score=sanitize_score(child.rerank_score),
                    rrf_score=_score(child.rrf_score),
                )
            )
            continue
        previous = merged[position]
        merged[position] = MatchedChild(
            chunk_id=previous.chunk_id,
            rerank_score=_max_optional(previous.rerank_score, child.rerank_score),
            rrf_score=max(_score(previous.rrf_score), _score(child.rrf_score)),
        )
    return tuple(merged)


def _merge_parents(left: ParentResult, right: ParentResult) -> ParentResult:
    """Схлопывает два результата одного родителя, не мутируя входы."""

    return replace(
        left,
        score=max(_score(left.score), _score(right.score)),
        rrf_score=max(_score(left.rrf_score), _score(right.rrf_score)),
        breadcrumb=left.breadcrumb if left.breadcrumb is not None else right.breadcrumb,
        text=left.text or right.text,
        truncated=left.truncated or right.truncated,
        parent_missing=left.parent_missing and right.parent_missing,
        matched_children=_merge_children(
            tuple(left.matched_children), tuple(right.matched_children)
        ),
        document_id=left.document_id if left.document_id is not None else right.document_id,
        document_version=(
            left.document_version
            if left.document_version is not None
            else right.document_version
        ),
        chunk_id=left.chunk_id if left.chunk_id is not None else right.chunk_id,
    )


def dedupe_parents(results: Sequence[ParentResult]) -> tuple[ParentResult, ...]:
    """Дедуплицирует родителей: ``score = max``, ``matched_children`` объединяются.

    Возвращает новый кортеж, отсортированный по ``score`` desc, тай-брейк —
    ``parent_id``/``chunk_id`` asc. Входные ``ParentResult`` не изменяются.
    """

    merged: dict[tuple[Any, ...], ParentResult] = {}
    for result in results:
        key = _parent_key(result)
        current = merged.get(key)
        if current is None:
            merged[key] = replace(
                result,
                score=_score(result.score),
                rrf_score=_score(result.rrf_score),
                matched_children=_merge_children((), tuple(result.matched_children)),
            )
        else:
            merged[key] = _merge_parents(current, result)

    ordered = sorted(
        merged.values(),
        key=lambda item: (
            -_score(item.score),
            item.parent_id or item.chunk_id or "",
        ),
    )
    return tuple(ordered)


def _json_default(value: Any) -> Any:
    """Canonical-JSON для доменных типов (UUID/enum/datetime/последовательности)."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (tuple, list)):
        return list(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def config_hash(payload: Mapping[str, Any]) -> str:
    """SHA-256 canonical JSON конфигурации коллекции (Приложение F).

    ``sort_keys=True`` и компактные separators фиксируют порядок полей;
    один payload всегда даёт один hash независимо от порядка вставки ключей.
    Функция не изменяет входной словарь.
    """

    try:
        canonical = json.dumps(
            dict(payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "configuration payload must be a finite JSON-serializable mapping"
        ) from exc
    return sha256(canonical.encode("utf-8")).hexdigest()
