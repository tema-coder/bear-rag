"""Детерминированный stub dense-эмбеддингов для offline-тестов.

Stub **не семантический**: он нужен только для проверки проводки
(чанкинг → индексация → поиск) без весов и сети (REQ-10, AC-10).
Автоматического fallback на него при ошибке реальной модели нет.

Вектор строится так: ``sha256(text)`` → seed → ``random.Random`` →
равномерные значения → L2-нормализация. Два вызова на одном тексте дают
побайтово равный вектор, разные тексты — разные.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import List, Optional, Sequence

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.ports import EmbeddingProvider, ModelInfo

__all__ = ["StubEmbeddingProvider"]

_STUB_PROVIDER = "stub"
_STUB_MODEL_NAME = "stub"


class StubEmbeddingProvider(EmbeddingProvider):
    """Детерминированный провайдер заданной размерности ``EMBEDDING_DIM``."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings if settings is not None else default_settings
        self._dimension = int(self._settings.EMBEDDING_DIM)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big")
        rng = random.Random(seed)
        values = [rng.uniform(-1.0, 1.0) for _ in range(self._dimension)]
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0.0:  # pragma: no cover - практически недостижимо
            return [0.0] * self._dimension
        return [value / norm for value in values]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed(text) for text in texts]

    # ``embed_query`` намеренно не переопределяется: stub не различает
    # документ и запрос, поэтому наследуется ``embed`` из порта.

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider=_STUB_PROVIDER,
            model_name=_STUB_MODEL_NAME,
            revision=None,
            dimension=self._dimension,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )
