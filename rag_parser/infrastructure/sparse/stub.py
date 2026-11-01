"""Детерминированный sparse-stub для offline-тестов (``SPARSE_PROVIDER=stub``).

Stub **не семантический** и не лексический: он нужен только для проверки
проводки (чанкинг → sparse-вектор → поиск) без весов и сети (REQ-10).
Автоматического fallback на него при ошибке реальной модели нет.

Индекс терма — ``sha256`` нормализованного токена (``lower`` + ``split``),
взятый по модулю фиксированного размера «словаря»; вес — ``1 + b/255`` из
следующего байта дайджеста (строго ``> 0``). Коллизии схлопываются через
``max``. Два вызова на одном тексте дают побайтово равный вектор, разные
тексты — разные (с точностью до коллизий хэша).
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.ports import ModelInfo, SparseEncoder, SparseVector
from rag_parser.infrastructure.sparse._common import finalize_sparse

__all__ = ["StubSparseEncoder", "STUB_VOCAB_SIZE"]

_SPARSE_ROLE = "sparse"
_PROVIDER = "stub"
# Индексы должны влезать в uint32; 1M с запасом хватает, чтобы коллизии
# были редки на реальных текстах, и остаётся читаемым в отладке.
STUB_VOCAB_SIZE = 1 << 20


def _normalized_tokens(text: str) -> List[str]:
    """Нормализация для детерминизма: ``lower`` + разбиение по пробелам."""
    return [token for token in text.lower().split() if token]


class StubSparseEncoder(SparseEncoder):
    """Детерминированный sparse-энкодер по ``sha256`` токенов.

    Асимметричного query-пути нет — ``encode_query == encode`` (порт ``SparseEncoder``).
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings if settings is not None else default_settings

    @property
    def model_name(self) -> str:
        return _PROVIDER

    def encode(self, text: str) -> SparseVector:
        # Локальный словарь создан в этой же функции — in-place ``max``
        # допустим (AGENTS.md п.7), наружу уходит только SparseVector.
        scores: Dict[int, float] = {}
        for token in _normalized_tokens(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % STUB_VOCAB_SIZE
            value = 1.0 + digest[8] / 255.0
            if value > scores.get(index, 0.0):
                scores[index] = value
        return finalize_sparse(scores, int(self._settings.SPARSE_TOP_TERMS))

    def encode_batch(self, texts: Sequence[str]) -> List[SparseVector]:
        """Батчевое кодирование; порядок = порядок входа."""
        return [self.encode(text) for text in texts]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role=_SPARSE_ROLE,
            provider=_PROVIDER,
            model_name=self.model_name,
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=int(self._settings.SPARSE_MAX_TOKENS),
            loaded=True,
        )
