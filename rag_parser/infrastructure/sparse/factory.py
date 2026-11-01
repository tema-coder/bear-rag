"""Фабрика sparse-энкодера по ENV (``SPARSE_PROVIDER``).

Правила (REQ-9, REQ-10, REQ-27):

* реестр ``{neural_sparse, splade, lexical, stub}``;
* неизвестное значение → :class:`ConfigurationError` **при старте**
  (проверяется до кэша, поэтому ошибка видна даже после ``reset``);
* экземпляр кэшируется через ``functools.lru_cache(maxsize=1)``: два вызова
  без аргументов возвращают один объект; :func:`reset_sparse_cache`
  создаёт новый;
* никакого авто-fallback: недоступные веса дают
  :class:`ModelUnavailableError`, а не тихое переключение на ``stub``.

``splade`` и ``neural_sparse`` — один класс :class:`NeuralSparseEncoder` с
разной нелинейностью; ``naver/splade-v3`` (CC-BY-NC-SA-4.0) дефолтом не
является (решение B5): имя чекпоинта задаёт ``SPARSE_MODEL_NAME``.

Модуль не импортирует ``torch``/``transformers``/``tiktoken`` на уровне
модуля (AC-6): конструкторы классов ничего тяжёлого не импортируют.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, Optional

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import SparseEncoder
from rag_parser.infrastructure.sparse.lexical import LexicalSparseEncoder
from rag_parser.infrastructure.sparse.neural_sparse import (
    PROVIDER_NEURAL_SPARSE,
    PROVIDER_SPLADE,
    NeuralSparseEncoder,
)
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder

__all__ = ["build_sparse_encoder", "reset_sparse_cache", "sparse_provider_names"]

EncoderBuilder = Callable[[Optional[Settings]], SparseEncoder]


def _build_neural_sparse(settings: Optional[Settings] = None) -> SparseEncoder:
    return NeuralSparseEncoder(settings, provider=PROVIDER_NEURAL_SPARSE)


def _build_splade(settings: Optional[Settings] = None) -> SparseEncoder:
    return NeuralSparseEncoder(settings, provider=PROVIDER_SPLADE)


def _build_lexical(settings: Optional[Settings] = None) -> SparseEncoder:
    return LexicalSparseEncoder(settings)


def _build_stub(settings: Optional[Settings] = None) -> SparseEncoder:
    return StubSparseEncoder(settings)


_PROVIDERS: Dict[str, EncoderBuilder] = {
    PROVIDER_NEURAL_SPARSE: _build_neural_sparse,
    PROVIDER_SPLADE: _build_splade,
    "lexical": _build_lexical,
    "stub": _build_stub,
}


def sparse_provider_names() -> tuple:
    """Имена зарегистрированных провайдеров (для сообщений и тестов)."""
    return tuple(_PROVIDERS)


def _unknown_provider_error(name: str) -> ConfigurationError:
    known = ", ".join(sorted(_PROVIDERS))
    return ConfigurationError(
        f"unknown SPARSE_PROVIDER {name!r}; expected one of: {known}"
    )


def _create_encoder(name: str) -> SparseEncoder:
    builder = _PROVIDERS.get(name)
    if builder is None:
        raise _unknown_provider_error(name)
    return builder()


@lru_cache(maxsize=1)
def _cached_encoder() -> SparseEncoder:
    """Создаёт энкодер один раз на процесс (REQ-27)."""
    return _create_encoder(str(default_settings.SPARSE_PROVIDER))


def build_sparse_encoder(settings: Optional[Settings] = None) -> SparseEncoder:
    """Возвращает sparse-энкодер, выбранный по ``SPARSE_PROVIDER``.

    :param settings: альтернативные настройки (тесты, отдельный контур);
        при ``None`` используется глобальный ``settings`` и включается кэш
        «один объект на процесс».
    """
    source = settings if settings is not None else default_settings
    name = str(source.SPARSE_PROVIDER)
    # Валидация ДО кэша: неверный ENV падает при старте, а не при запросе.
    if name not in _PROVIDERS:
        raise _unknown_provider_error(name)
    if settings is not None:
        return _PROVIDERS[name](settings)
    return _cached_encoder()


def reset_sparse_cache() -> None:
    """Сбрасывает кэш фабрики (для тестов и смены ENV на лету)."""
    _cached_encoder.cache_clear()
