"""Фабрика реранкера по ENV (``RERANKER_PROVIDER``).

Правила (REQ-9, REQ-10, REQ-25):

* реестр ``{"qwen3": Qwen3Reranker, "stub": StubReranker}``;
* неизвестное значение → :class:`ConfigurationError` **при старте**
  (проверяется до кэша, поэтому ошибка видна даже после ``reset``);
* экземпляр кэшируется через ``functools.lru_cache(maxsize=1)``: два
  вызова возвращают один объект; :func:`reset_reranker_cache` создаёт новый;
* реранкер **не** загружается при создании: это делает первый
  ``rerank()`` (REQ-25). Если ``use_rerank=False``, ``SearchService`` в I3
  фабрику не вызывает;
* никакого авто-fallback: ошибка qwen3 пробрасывается как
  :class:`ModelUnavailableError`.

Модуль не импортирует ``torch``/``transformers`` на уровне модуля.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Type

from rag_parser.core.config import settings as default_settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import Reranker
from rag_parser.infrastructure.rerank.qwen3.provider import Qwen3Reranker
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker

__all__ = ["build_reranker", "reset_reranker_cache"]

_PROVIDERS: Dict[str, Type[Reranker]] = {
    "qwen3": Qwen3Reranker,
    "stub": StubReranker,
}


def _unknown_provider_error(name: str) -> ConfigurationError:
    known = ", ".join(sorted(_PROVIDERS))
    return ConfigurationError(
        f"unknown RERANKER_PROVIDER {name!r}; expected one of: {known}"
    )


def _create_reranker(name: str) -> Reranker:
    reranker_cls = _PROVIDERS.get(name)
    if reranker_cls is None:
        raise _unknown_provider_error(name)
    return reranker_cls()


@lru_cache(maxsize=1)
def _cached_reranker() -> Reranker:
    """Создаёт реранкер один раз на процесс (REQ-27-аналог для реранка)."""
    return _create_reranker(str(default_settings.RERANKER_PROVIDER))


def build_reranker() -> Reranker:
    """Возвращает кэшированный реранкер, выбранный по ``RERANKER_PROVIDER``."""
    name = str(default_settings.RERANKER_PROVIDER)
    # Валидация ДО кэша: неверный ENV падает при старте, а не при запросе.
    if name not in _PROVIDERS:
        raise _unknown_provider_error(name)
    return _cached_reranker()


def reset_reranker_cache() -> None:
    """Сбрасывает кэш фабрики (для тестов и смены ENV на лету)."""
    _cached_reranker.cache_clear()
