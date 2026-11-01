"""Semantic-чанкер на общем dense-провайдере (REQ-26, REQ-27).

Эмбеддинги берутся из того же :class:`~rag_parser.core.ports.EmbeddingProvider`,
что и индексация: второго чекпоинта и ``sentence-transformers`` здесь нет.
Провайдер либо инъецируется (тесты, композиция), либо берётся из process-wide
кэша фабрики ``build_embedding_provider()``.

Модуль остаётся лёгким: ``chonkie``, ``numpy`` и мост
``ChonkieEmbeddingAdapter`` импортируются только внутри методов, поэтому
``import rag_parser.chunkers.semantic`` не тянет ``torch``/``transformers``/
``chonkie`` (TECH-9, REQ-24).
"""

from typing import TYPE_CHECKING, List, Optional

from rag_parser.chunkers.base import BaseChunker, Chunk

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from rag_parser.core.ports import EmbeddingProvider

CHUNKER_NAME = "semantic"
DEFAULT_THRESHOLD = 0.5

_SENTENCE_END_RE = None


def _count_sentences(text: str) -> int:
    import re

    global _SENTENCE_END_RE
    if _SENTENCE_END_RE is None:
        _SENTENCE_END_RE = re.compile(r"[.!?]+\s+")
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, len(_SENTENCE_END_RE.split(stripped)))


class SemanticChunkerRAG(BaseChunker):
    """Семантический чанкер поверх chonkie ``SemanticChunker``.

    Источник эмбеддингов — переданный ``provider`` или общий провайдер
    процесса из :func:`~rag_parser.infrastructure.embeddings.qwen3.factory.build_embedding_provider`
    (``lru_cache(maxsize=1)``). Конструктор веса **не** загружает: и провайдер,
    и chonkie-чанкер создаются лениво, поэтому импорт и инстанцирование этого
    класса не требуют ни сети, ни ``torch``.

    Args:
        chunk_size: Максимальный размер чанка в токенах.
        overlap: Перекрытие (метаданные; алгоритм chonkie его не использует).
        source: Источник по умолчанию, если в ``metadata`` нет ``"source"``.
        threshold: Порог семантической близости, строго между 0 и 1.
        provider: Провайдер dense-эмбеддингов (общий с индексацией). ``None`` —
            взять из кэша фабрики.
        min_sentences_per_chunk: Минимум предложений в чанке.
    """

    name = CHUNKER_NAME

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None,
        source: str = "document",
        threshold: Optional[float] = None,
        provider: Optional["EmbeddingProvider"] = None,
        min_sentences_per_chunk: int = 2,
    ) -> None:
        from rag_parser.core.config import settings

        self.chunk_size = int(
            settings.DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
        )
        self.overlap = int(settings.DEFAULT_OVERLAP if overlap is None else overlap)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.threshold = float(
            settings.SEMANTIC_THRESHOLD if threshold is None else threshold
        )
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be strictly between 0 and 1")
        self.source = source
        self.min_sentences_per_chunk = min_sentences_per_chunk
        self._provider = provider
        self._chunker = None

    def _get_provider(self) -> "EmbeddingProvider":
        """Возвращает инъецированный провайдер или общий провайдер процесса.

        Фабрика импортируется лениво: модуль чанкера не должен тянуть
        инфраструктуру при импорте. Полученный из кэша экземпляр запоминается,
        чтобы повторные вызовы не трогали фабрику вовсе.
        """
        provider = self._provider
        if provider is None:
            from rag_parser.infrastructure.embeddings.qwen3.factory import (
                build_embedding_provider,
            )

            provider = build_embedding_provider()
            self._provider = provider
        return provider

    def _get_chunker(self):
        """Лениво создаёт chonkie ``SemanticChunker`` над провайдером.

        Меняется только источник эмбеддингов (REQ-27); ``threshold``,
        ``chunk_size`` и ``min_sentences_per_chunk`` передаются как раньше.
        """
        if self._chunker is None:
            from chonkie import SemanticChunker as _ChonkieSemanticChunker

            from rag_parser.chunkers.chonkie_embeddings import (
                ChonkieEmbeddingAdapter,
            )

            self._chunker = _ChonkieSemanticChunker(
                embedding_model=ChonkieEmbeddingAdapter(self._get_provider()),
                threshold=self.threshold,
                chunk_size=self.chunk_size,
                min_sentences_per_chunk=self.min_sentences_per_chunk,
            )
        return self._chunker

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """Режет текст на семантические чанки.

        Входной ``metadata`` не мутируется: в чанк попадает его копия без
        ``"source"``. ``encoder``/``model`` берутся из ``provider.info()``,
        остальные ключи — как раньше.
        """
        metadata = metadata or {}
        if not text or not text.strip():
            return []
        source = metadata.get("source", self.source)
        extra = {key: value for key, value in metadata.items() if key != "source"}
        info = self._get_provider().info()
        chunks: List[Chunk] = []
        for index, raw in enumerate(self._get_chunker().chunk(text)):
            # Провенанс и счётчики фиксированы: `**extra` идёт ПЕРВЫМ, поэтому
            # входной metadata не может подменить `encoder`/`model`/`chunker`/
            # `token_count`/`chunk_index`/`threshold`/`semantic_score` (L-01).
            chunks.append(
                Chunk(
                    index=index,
                    text=raw.text,
                    tokens=raw.token_count,
                    source=source,
                    metadata={
                        **extra,
                        "chunk_index": index,
                        "chunker": self.name,
                        "token_count": raw.token_count,
                        "sentences": _count_sentences(raw.text),
                        "semantic_score": None,
                        "threshold": self.threshold,
                        "encoder": info.provider,
                        "model": info.model_name,
                        "chunk_size": self.chunk_size,
                        "overlap": self.overlap,
                        "min_sentences_per_chunk": self.min_sentences_per_chunk,
                    },
                )
            )
        return chunks


# Backwards-compatible alias for the pre-chonkie implementation.
SemanticChunker = SemanticChunkerRAG
