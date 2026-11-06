"""Детерминированные stub-провайдеры для offline-тестов (REQ-M9).

Stub не семантический: он проверяет проводку (resolver → поиск → реранк)
без весов и сети. Выход полностью детерминирован для одного входа.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections.abc import Sequence

from bear.domain.entities import ModelDescriptor, SparseVector
from bear.domain.ports import EmbeddingProvider, Reranker, SparseEncoder

from .config import ModelRuntimeSettings
from .manifest import REPO_ROOT, ModelEntry, descriptor_from_entry, entry_available

__all__ = ["StubDenseEmbedding", "StubReranker", "StubSparseEncoder", "finalize_sparse"]

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STUB_VOCAB_SIZE = 1 << 20


def finalize_sparse(scores: dict[int, float], top_terms: int) -> SparseVector:
    """Инварианты REQ-M5: индексы возрастают, веса > 0, длина ≤ top_terms."""
    if top_terms <= 0:
        raise ValueError("top_terms must be greater than 0")
    cleaned = {
        int(index): float(value)
        for index, value in scores.items()
        if int(index) >= 0 and float(value) > 0.0
    }
    if not cleaned:
        return SparseVector(indices=(), values=())
    ranked = sorted(cleaned.items(), key=lambda item: item[1], reverse=True)[:top_terms]
    ranked.sort(key=lambda item: item[0])
    return SparseVector(
        indices=tuple(index for index, _ in ranked),
        values=tuple(value for _, value in ranked),
    )


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _descriptor(entry: ModelEntry, *, loaded: bool) -> ModelDescriptor:
    return descriptor_from_entry(
        entry,
        available=entry_available(entry, repo_root=REPO_ROOT),
        loaded=loaded,
    )


class StubDenseEmbedding(EmbeddingProvider):
    """Детерминированный dense-вектор из ``sha256`` текста."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._dimension = int(entry.dimension or 64)
        self._loaded = True

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str, *, query: bool) -> list[float]:
        payload = text
        if query and self._entry.query_instruction:
            payload = f"Instruct: {self._entry.query_instruction}\nQuery:{text}"
        values: list[float] = []
        counter = 0
        while len(values) < self._dimension:
            digest = hashlib.sha256(f"{counter}:{payload}".encode()).digest()
            for offset in range(0, len(digest), 4):
                if len(values) >= self._dimension:
                    break
                chunk = int.from_bytes(digest[offset : offset + 4], "big")
                values.append((chunk / 0xFFFFFFFF) * 2.0 - 1.0)
            counter += 1
        if self._entry.normalize:
            norm = math.sqrt(sum(value * value for value in values))
            if norm > 0.0:
                values = [value / norm for value in values]
        return values

    async def embed(self, text: str) -> list[float]:
        return self._vector(text, query=False)

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        source = tuple(str(text) for text in texts)
        return await asyncio.to_thread(lambda: [self._vector(text, query=False) for text in source])

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text, query=True)

    def info(self) -> ModelDescriptor:
        return _descriptor(self._entry, loaded=self._loaded)

    def unload(self) -> None:
        self._loaded = False


class StubSparseEncoder(SparseEncoder):
    """Детерминированный sparse-вектор по ``sha256`` токенов."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._loaded = True

    def _encode(self, text: str) -> SparseVector:
        scores: dict[int, float] = {}
        for token in text.lower().split():
            if not token:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % _STUB_VOCAB_SIZE
            value = 1.0 + digest[8] / 255.0
            if value > scores.get(index, 0.0):
                scores[index] = value
        return finalize_sparse(scores, self._settings.sparse_top_terms)

    async def encode(self, text: str) -> SparseVector:
        return self._encode(text)

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        return await asyncio.to_thread(lambda: [self._encode(text) for text in source])

    async def encode_query(self, text: str) -> SparseVector:
        return self._encode(text)

    def info(self) -> ModelDescriptor:
        return _descriptor(self._entry, loaded=self._loaded)

    def unload(self) -> None:
        self._loaded = False


class StubReranker(Reranker):
    """Скор = доля уникальных токенов запроса, найденных в пассаже."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._loaded = True

    def _score(self, query: str, passages: Sequence[str]) -> list[float]:
        query_tokens = set(_tokens(query))
        if not query_tokens:
            return [0.0 for _ in passages]
        return [
            len(query_tokens & set(_tokens(passage))) / len(query_tokens)
            for passage in passages
        ]

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        source = tuple(str(passage) for passage in passages)
        return await asyncio.to_thread(lambda: self._score(query, source))

    def info(self) -> ModelDescriptor:
        return _descriptor(self._entry, loaded=self._loaded)

    def unload(self) -> None:
        self._loaded = False

