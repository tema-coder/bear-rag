"""Детерминированный stub-реранкер для offline-тестов (``RERANKER_PROVIDER=stub``).

Stub **не семантический**: он нужен только для проверки проводки
(поиск → реранк → сортировка) без весов и сети (REQ-10, AC-10).
Автоматического fallback на него при ошибке реальной модели нет.

Скор — доля уникальных токенов запроса, найденных в пассаже
(``lower`` + regex ``\\w+``), то есть значение в ``[0, 1]``. Чем больше
совпадений, тем строго больше скор; одинаковый вход даёт одинаковый выход.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Set

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.ports import ModelInfo, Reranker

__all__ = ["StubReranker"]

_ROLE = "rerank"
_PROVIDER = "stub"
_STUB_MODEL_NAME = "stub"

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> List[str]:
    """Нормализация: ``lower`` + разбиение по ``\\w+``."""
    return _TOKEN_RE.findall(text.lower())


def _overlap_score(query_tokens: Set[str], passage_tokens: Set[str]) -> float:
    """Доля токенов запроса, присутствующих в пассаже (в ``[0, 1]``)."""
    if not query_tokens:
        return 0.0
    return len(query_tokens & passage_tokens) / len(query_tokens)


class StubReranker(Reranker):
    """Детерминированный реранкер по пересечению токенов."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings if settings is not None else default_settings

    @property
    def model_name(self) -> str:
        return _STUB_MODEL_NAME

    def rerank(self, query: str, passages: Sequence[str]) -> List[float]:
        """Score каждого пассажа; длина и порядок совпадают с ``passages``."""
        query_tokens = set(_tokens(query))
        return [
            _overlap_score(query_tokens, set(_tokens(passage)))
            for passage in passages
        ]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role=_ROLE,
            provider=_PROVIDER,
            model_name=self.model_name,
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=int(self._settings.RERANKER_MAX_TOKENS),
            loaded=True,
        )
