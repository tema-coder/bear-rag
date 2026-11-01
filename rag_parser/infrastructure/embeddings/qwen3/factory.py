"""Фабрика dense-провайдера по ENV (``EMBEDDING_PROVIDER``).

Правила (REQ-9, REQ-10, REQ-27):

* реестр ``{"qwen3": Qwen3EmbeddingProvider, "stub": StubEmbeddingProvider}``;
* неизвестное значение → :class:`ConfigurationError` **при старте**
  (проверяется до кэша, поэтому ошибка видна даже после ``reset``);
* экземпляр кэшируется через ``functools.lru_cache(maxsize=1)``: два вызова
  возвращают один объект; :func:`reset_provider_cache` создаёт новый;
* никакого авто-fallback на stub: ошибка загрузки qwen3 пробрасывается
  как :class:`ModelUnavailableError`.

Модуль не импортирует ``torch``/``transformers`` на уровне модуля.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Type

from rag_parser.core.config import settings as default_settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import EmbeddingProvider
from rag_parser.infrastructure.embeddings.qwen3.provider import Qwen3EmbeddingProvider
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider

__all__ = ["build_embedding_provider", "reset_provider_cache"]

_PROVIDERS: Dict[str, Type[EmbeddingProvider]] = {
    "qwen3": Qwen3EmbeddingProvider,
    "stub": StubEmbeddingProvider,
}


def _unknown_provider_error(name: str) -> ConfigurationError:
    known = ", ".join(sorted(_PROVIDERS))
    return ConfigurationError(
        f"unknown EMBEDDING_PROVIDER {name!r}; expected one of: {known}"
    )


def _create_provider(name: str) -> EmbeddingProvider:
    provider_cls = _PROVIDERS.get(name)
    if provider_cls is None:
        raise _unknown_provider_error(name)
    return provider_cls()


@lru_cache(maxsize=1)
def _cached_provider() -> EmbeddingProvider:
    """Создаёт провайдера один раз на процесс (REQ-27)."""
    return _create_provider(str(default_settings.EMBEDDING_PROVIDER))


def build_embedding_provider() -> EmbeddingProvider:
    """Возвращает кэшированный провайдер, выбранный по ``EMBEDDING_PROVIDER``."""
    name = str(default_settings.EMBEDDING_PROVIDER)
    # Валидация ДО кэша: неверный ENV падает при старте, а не при запросе.
    if name not in _PROVIDERS:
        raise _unknown_provider_error(name)
    return _cached_provider()


def reset_provider_cache() -> None:
    """Сбрасывает кэш фабрики (для тестов и смены ENV на лету)."""
    _cached_provider.cache_clear()
