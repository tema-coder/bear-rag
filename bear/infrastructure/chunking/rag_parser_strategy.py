"""``ChunkingStrategy`` и фабрика поверх ``rag_parser`` (REQ-B4).

Синхронный ``HybridRagChunker.chunk_architectural`` уходит в
``asyncio.to_thread``. Маппинг в доменный ``Chunk`` переносит
``parent_kind``/``chunk_order``/``breadcrumb``/``block_type`` из metadata
внутреннего чанка.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast
from uuid import UUID

from bear.domain.entities import Chunk, ParsedDocument
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.errors import ConfigurationError

__all__ = ["ChunkingStrategyFactory", "RagParserChunkingStrategy"]

_StrategyName = Literal["token", "sentence", "semantic", "recursive"]
_STRATEGIES = frozenset({"token", "sentence", "semantic", "recursive"})


class RagParserChunkingStrategy:
    """Асинхронная обёртка синхронного rag_parser-чанкера."""

    def __init__(self, chunker, *, document_version: int = 1) -> None:
        self._chunker = chunker
        self._document_version = int(document_version)

    async def chunk(
        self,
        parsed: ParsedDocument,
        config: Mapping[str, Any],
    ) -> list[Chunk]:
        import asyncio

        version = int(config.get("document_version", self._document_version))
        raw_chunks = await asyncio.to_thread(
            self._chunker.chunk_architectural, parsed, version
        )
        return [_to_domain(item) for item in raw_chunks]


class ChunkingStrategyFactory:
    """Создаёт стратегию по имени/параметрам; неизвестное имя — ошибка."""

    def __init__(
        self,
        *,
        embedding_provider=None,
        defaults: Mapping[str, Any] | None = None,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._defaults = dict(defaults or {})

    def create(
        self,
        strategy: str | Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> RagParserChunkingStrategy:
        if isinstance(strategy, Mapping) and params is None:
            params = strategy
            strategy = None
        merged = {**self._defaults, **dict(params or {})}
        name = str(strategy or merged.pop("strategy", "recursive")).strip().lower()
        if name not in _STRATEGIES:
            raise ConfigurationError(
                f"chunking strategy: unsupported {name!r}; expected one of "
                + ", ".join(sorted(_STRATEGIES))
            )
        merged.pop("strategy", None)
        strategy_name = cast(_StrategyName, name)
        chunk_size = merged.get("chunk_size")
        overlap = merged.get("overlap")
        if chunk_size is not None:
            chunk_size = int(chunk_size)
            if chunk_size < 1:
                raise ConfigurationError("chunk_size must be >= 1")
        if overlap is not None:
            overlap = int(overlap)
            if overlap < 0:
                raise ConfigurationError("overlap must be >= 0")
            if chunk_size is not None and overlap >= chunk_size:
                raise ConfigurationError("overlap must be smaller than chunk_size")
        threshold = merged.get("threshold")
        document_version = int(merged.get("document_version", 1))

        from rag_parser.chunkers.hybrid import HybridRagChunker

        chunker = HybridRagChunker(
            text_strategy=strategy_name,
            chunk_size=chunk_size,
            overlap=overlap,
            threshold=None if threshold is None else float(threshold),
            embedding_provider=self._embedding_provider,
        )
        return RagParserChunkingStrategy(chunker, document_version=document_version)

    def from_config(self, config: Mapping[str, Any]) -> RagParserChunkingStrategy:
        return self.create(config.get("strategy"), config)


def _to_domain(item) -> Chunk:
    metadata = dict(getattr(item, "metadata", {}) or {})
    parent_kind = _parent_kind(metadata.get("parent_kind"))
    block_type = _block_type(metadata.get("block_type"))
    return Chunk(
        id=_uuid(getattr(item, "id", None)),
        document_id=_uuid(item.document_id),
        document_version=int(getattr(item, "document_version", 1)),
        sequence=int(item.sequence),
        text=str(item.text),
        token_count=int(getattr(item, "token_count", 0)),
        text_for_embedding=getattr(item, "text_for_embedding", None),
        parent_id=metadata.get("parent_id"),
        parent_kind=parent_kind,
        chunk_order=int(metadata.get("chunk_order", 0)),
        breadcrumb=metadata.get("breadcrumb"),
        block_type=block_type,
        metadata=metadata,
    )


def _parent_kind(value) -> ParentKind:
    if isinstance(value, ParentKind):
        return value
    try:
        return ParentKind(str(value)) if value is not None else ParentKind.NONE
    except ValueError as exc:
        raise ConfigurationError("chunk has an unknown parent_kind") from exc


def _block_type(value) -> ContentBlockType:
    if isinstance(value, ContentBlockType):
        return value
    try:
        return ContentBlockType(str(value)) if value is not None else ContentBlockType.TEXT
    except ValueError as exc:
        raise ConfigurationError("chunk has an unknown block_type") from exc


def _uuid(value) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError("chunk has an invalid UUID") from exc
