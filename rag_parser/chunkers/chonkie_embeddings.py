"""Мост ``EmbeddingProvider`` → chonkie ``BaseEmbeddings`` (REQ-26, RISK-11).

``chonkie.SemanticChunker`` умеет работать с готовым объектом эмбеддингов, но
ожидает контракт ``BaseEmbeddings``: ``embed``/``embed_batch`` возвращают
``numpy``-вектора, а ``get_tokenizer()`` — **объект** с ``count_tokens_batch``
(в chonkie 1.7 — ``TiktokenAutoTokenizer``). Этот модуль даёт такой мост,
поверх **того же** :class:`~rag_parser.core.ports.EmbeddingProvider`, что и
индексация: второго чекпоинта и ``sentence-transformers`` здесь нет.

Импорт модуля тянет ``chonkie`` → ``numpy`` (и ``tiktoken``), поэтому он
подключается только semantic-чанкером; ``rag_parser.chunkers.__init__``
остаётся ленивым (TECH-9, REQ-24).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Sequence

import numpy as np
from chonkie import BaseEmbeddings
from chonkie.tokenizer import AutoTokenizer

from rag_parser.chunkers.tokenization import ensure_encoding
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import EmbeddingProvider

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from chonkie.tokenizer import TokenizerProtocol

__all__ = ["ChonkieEmbeddingAdapter"]

#: Кодировка токенайзера: та же, что у ``TiktokenAutoTokenizer`` по умолчанию.
_TOKENIZER_ENCODING = "cl100k_base"

#: Общий токенайзер процесса: кодировка неизменяема, объект потокобезопасен
#: для чтения, поэтому кэш на уровне модуля экономит загрузку BPE-таблиц.
_TOKENIZER_CACHE: "AutoTokenizer | None" = None


def _shared_tokenizer() -> "AutoTokenizer":
    """Возвращает общий ``TiktokenAutoTokenizer`` (RISK-11, M-01).

    Кодировка берётся через :func:`~rag_parser.chunkers.tokenization.ensure_encoding`:
    по умолчанию сеть не используется (вендоренный BPE-файл), а холодный
    кэш без ``TIKTOKEN_ALLOW_DOWNLOAD=1`` даёт ``ModelUnavailableError``.

    Returns:
        Токенайзер с ``count_tokens_batch``/``encode``/``decode``.
    """
    global _TOKENIZER_CACHE
    tokenizer = _TOKENIZER_CACHE
    if tokenizer is None:
        tokenizer = AutoTokenizer(ensure_encoding(_TOKENIZER_ENCODING))
        _TOKENIZER_CACHE = tokenizer
    return tokenizer


def _as_vector(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Копирует вектор провайдера в независимый ``np.float32``-массив.

    ``np.array(..., dtype=...)`` всегда создаёт новый массив: результат не
    алиасит ни список провайдера, ни его внутренний ``numpy``-буфер, поэтому
    мутация возвращённого вектора не портит состояние провайдера
    (immutability).
    """
    return np.array(values, dtype=np.float32)


class ChonkieEmbeddingAdapter(BaseEmbeddings):
    """Мост ``EmbeddingProvider`` → chonkie ``BaseEmbeddings`` (REQ-26).

    Ошибки провайдера (``ModelUnavailableError`` и др.) пробрасываются как
    есть: fallback на stub/другую модель запрещён (REQ-10).

    Args:
        provider: Провайдер dense-эмбеддингов, используемый и для индексации.
    """

    def __init__(self, provider: EmbeddingProvider) -> None:
        super().__init__()
        info = provider.info()
        self._provider = provider
        self._role = info.role
        self._tokenizer = _shared_tokenizer()

    def embed(self, text: str) -> np.ndarray:
        """Эмбеддинг одного текста (тот же провайдер, что у индексации)."""
        return _as_vector(self._provider.embed(text))

    def embed_batch(self, texts: Sequence[str]) -> List[np.ndarray]:
        """Батчевый эмбеддинг; порядок входа сохраняется.

        Raises:
            ConfigurationError: провайдер вернул не столько векторов, сколько
                было текстов.
        """
        inputs = list(texts)
        vectors = self._provider.embed_batch(inputs)
        if len(vectors) != len(inputs):
            raise ConfigurationError(
                "embedding provider returned "
                f"{len(vectors)} vectors for {len(inputs)} texts"
            )
        return [_as_vector(vector) for vector in vectors]

    @property
    def dimension(self) -> int:
        """Размерность векторов провайдера."""
        return self._provider.dimension

    def get_tokenizer(self) -> "TokenizerProtocol":
        """Токенайзер-объект для chonkie (с ``count_tokens_batch``)."""
        return self._tokenizer

    # ``similarity`` намеренно не переопределяется: косинус из
    # ``BaseEmbeddings`` корректен, провайдер уже L2-нормирует вектора.

    def __repr__(self) -> str:
        """Без секретов и текста документа — только роль модели."""
        return f"{type(self).__name__}(provider={self._role})"
