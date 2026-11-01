"""Фабрика векторного хранилища по ENV (``VECTOR_STORE``).

Правила (REQ-10, REQ-13):

* ``memory`` → :class:`InMemoryVectorStore` (офлайн-тесты/локальный контур);
* ``qdrant`` → :class:`ConfigurationError`: ветка ``QdrantVectorStore``
  появится в I3-T2, до этого тихого переключения на memory **нет**;
* любое иное значение → :class:`ConfigurationError` (никакого fallback:
  опечатка в ENV не должна незаметно менять бэкенд).

Значение читается через ``getattr(settings_or_singleton, "VECTOR_STORE",
"memory")``: новое поле в ``Settings`` здесь не добавляется (это делает
I3-T2 вместе с Qdrant-ветвью), а объект без атрибута (тестовый конфиг,
CLI) получает безопасный ``memory``.

Модуль зависит только от ``core`` и ``InMemoryVectorStore``: импорт не тянет
``torch``/``transformers``/``numpy``/``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

from typing import Any, Final

from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import VectorStore
from rag_parser.infrastructure.vector_store.memory import InMemoryVectorStore

__all__ = ["build_vector_store"]

#: Бэкенд в памяти процесса: единственный доступный в MVP (I3-T1).
MEMORY: Final[str] = "memory"

#: Qdrant-бэкенд: зарезервированное значение, реализация — I3-T2.
QDRANT: Final[str] = "qdrant"


def build_vector_store(settings: Any | None = None) -> VectorStore:
    """Возвращает хранилище, выбранное по ``VECTOR_STORE`` (default ``memory``).

    Args:
        settings: объект настроек (``Settings`` или любой с ``VECTOR_STORE``);
            ``None`` — глобальный синглтон ``rag_parser.core.config.settings``.
            Синглтон импортируется **лениво**: импорт пакета хранилища не должен
            создавать ``Settings()`` и падать на невалидном ENV (так ведёт себя
            health-check, который собирает настройки сам).

    Returns:
        :class:`InMemoryVectorStore` для ``memory``.

    Raises:
        ConfigurationError: ``VECTOR_STORE=qdrant`` (ветка ещё не реализована)
            или неизвестное значение. Сообщение содержит только значение
            переменной, без секретов.
    """
    if settings is None:
        # Локальный импорт: пакет хранилища импортируется health-check'ом до
        # создания Settings, и модульный импорт синглтона сломал бы его
        # обработку невалидного ENV (traceback вместо кода возврата).
        from rag_parser.core.config import settings as source
    else:
        source = settings
    name = getattr(source, "VECTOR_STORE", MEMORY)
    if name == MEMORY:
        return InMemoryVectorStore(source)
    if name == QDRANT:
        raise ConfigurationError("VECTOR_STORE=qdrant is not available yet (I3-T2)")
    raise ConfigurationError(
        f"unknown VECTOR_STORE {name!r}; expected one of: {MEMORY}, {QDRANT}"
    )
