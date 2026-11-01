"""Порты векторного контура: DTO и ABC.

Единственный источник контрактов для embedding / sparse / rerank / vector store
(Приложение A.1 ТЗ ``embedding-qdrant-mvp``). Модуль зависит только от stdlib:
никаких runtime-импортов ``numpy``, ``torch``, ``transformers``,
``qdrant_client``, ``pydantic`` (TECH-9).

Векторы в сигнатурах — ``list[float]`` / ``Sequence[float]`` /
``tuple[float, ...]``, а не ``np.ndarray``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Sequence
from uuid import UUID

__all__ = [
    "EmbeddingProvider",
    "IndexStats",
    "ModelInfo",
    "Reranker",
    "RetrievalFilters",
    "SearchHit",
    "SparseEncoder",
    "SparseVector",
    "VectorPoint",
    "VectorStore",
]


@dataclass(frozen=True)
class SparseVector:
    """Разреженный вектор (индексы токенов + веса)."""

    indices: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class ModelInfo:
    """Метаданные загруженной модели."""

    role: Literal["dense", "sparse", "rerank"]
    provider: str
    model_name: str
    revision: str | None
    dimension: int | None
    device: str
    dtype: str
    max_tokens: int | None
    loaded: bool


@dataclass(frozen=True)
class RetrievalFilters:
    """Фильтры поиска; ``session_id`` обязателен (RISK-6)."""

    session_id: str                      # обязателен, None запрещён
    tenant_id: str | None = None
    space_id: str | None = None
    document_id: str | None = None
    document_version: int | None = None
    block_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class VectorPoint:
    """Точка индекса: id, dense и sparse векторы, payload."""

    id: UUID
    dense: tuple[float, ...]
    sparse: SparseVector
    payload: dict[str, Any]


@dataclass(frozen=True)
class SearchHit:
    """Результат поиска с покомпонентными скорами."""

    chunk_id: str
    score: float
    payload: dict[str, Any]
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class IndexStats:
    """Сводка по коллекции."""

    collection: str
    points: int
    dimension: int
    sparse: bool
    distance: str


class EmbeddingProvider(ABC):
    """Провайдер dense-эмбеддингов."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Размерность вектора."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Эмбеддинг документа."""

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Батчевый эмбеддинг документов."""

    def embed_query(self, text: str) -> list[float]:
        """Асимметричный запрос; по умолчанию = embed()."""
        return self.embed(text)

    @abstractmethod
    def info(self) -> ModelInfo:
        """Метаданные модели."""


class SparseEncoder(ABC):
    """Кодировщик разреженных векторов (lexical)."""

    @abstractmethod
    def encode(self, text: str) -> SparseVector:
        """Разреженный вектор документа."""

    @abstractmethod
    def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        """Батчевое кодирование."""

    def encode_query(self, text: str) -> SparseVector:
        """Асимметричный запрос; по умолчанию = encode() (REQ-12, L-01)."""
        return self.encode(text)

    @abstractmethod
    def info(self) -> ModelInfo:
        """Метаданные модели."""


class Reranker(ABC):
    """Переранжировщик найденных пассажей."""

    @abstractmethod
    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Возвращает score для каждого passage в исходном порядке."""

    @abstractmethod
    def info(self) -> ModelInfo:
        """Метаданные модели."""


class VectorStore(ABC):
    """Хранилище векторов (dense + sparse)."""

    @abstractmethod
    def ensure_collection(self) -> None:
        """Создаёт/проверяет коллекцию."""

    @abstractmethod
    def upsert(self, points: Sequence[VectorPoint]) -> int:
        """Вставляет/обновляет точки; возвращает их число."""

    @abstractmethod
    def delete(self, filters: RetrievalFilters) -> int:
        """Удаляет точки по фильтрам; возвращает их число."""

    @abstractmethod
    def search(
        self,
        vector: Sequence[float],
        filters: RetrievalFilters,
        top_k: int,
    ) -> list[SearchHit]:
        """Плотный поиск top-k."""

    @abstractmethod
    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        """Dense top-prefetch + sparse top-prefetch, слитые клиентским RRF.

        Два отдельных запроса, а не `prefetch + FusionQuery`: Qdrant при
        нативной фузии не возвращает `dense_score`/`sparse_score`, а они
        нужны UI. Возвращает ≤ `top_k` хитов с заполненными тремя скорами.
        """

    @abstractmethod
    def stats(self, filters: RetrievalFilters) -> IndexStats:
        """Статистика по отфильтрованной части коллекции."""
