"""Фабрика векторного хранилища по ENV (``VECTOR_STORE``).

Правила (REQ-10, REQ-13):

* ``memory`` → :class:`InMemoryVectorStore` (офлайн-тесты/локальный контур);
* ``qdrant`` → :class:`QdrantVectorStore`: клиент строится по ``QDRANT_MODE``
  (``local`` — ``QDRANT_LOCAL_PATH`` или ``:memory:``, ``server`` — REST);
* любое иное значение → :class:`ConfigurationError` (никакого fallback:
  опечатка в ENV не должна незаметно менять бэкенд).

Значение читается через ``getattr(settings_or_singleton, "VECTOR_STORE",
"memory")``: объект без атрибута (тестовый конфиг, CLI) получает безопасный
``memory``.

**F-2:** ``ensure_collection()`` здесь **не** вызывается — единственная точка
инициализации схемы — ``api/composition.get_services()``.

Модуль не импортирует ``qdrant_client`` на уровне модуля (TECH-9, REQ-24):
ветка ``qdrant`` импортирует адаптер внутри функции, поэтому импорт пакета
(и health-check) не тянет клиент Qdrant.
"""

from __future__ import annotations

from typing import Any, Final

from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import VectorStore
from rag_parser.infrastructure.vector_store.memory import InMemoryVectorStore

__all__ = ["build_vector_store"]

#: Бэкенд в памяти процесса: офлайн-тесты и локальный контур.
MEMORY: Final[str] = "memory"

#: Qdrant-бэкенд (I3-T2): local/sparse/IDF, Docker для тестов не нужен.
QDRANT: Final[str] = "qdrant"


def _build_qdrant(settings: Any) -> VectorStore:
    """Собирает ``QdrantVectorStore`` и клиент по ``QDRANT_MODE``.

    Импорт адаптера локальный: ``qdrant_client`` не должен тянуться при
    импорте пакета хранилища (TECH-9). ``ensure_collection`` не вызывается —
    это делает composition root (F-2).
    """
    from rag_parser.infrastructure.vector_store.qdrant import (
        QdrantVectorStore,
        create_client,
    )

    return QdrantVectorStore(
        settings,
        client=create_client(settings),
        collection=getattr(settings, "QDRANT_COLLECTION", None),
    )


def build_vector_store(settings: Any | None = None) -> VectorStore:
    """Возвращает хранилище, выбранное по ``VECTOR_STORE`` (default ``memory``).

    Args:
        settings: объект настроек (``Settings`` или любой с ``VECTOR_STORE``);
            ``None`` — глобальный синглтон ``rag_parser.core.config.settings``.
            Синглтон импортируется **лениво**: импорт пакета хранилища не должен
            создавать ``Settings()`` и падать на невалидном ENV (так ведёт себя
            health-check, который собирает настройки сам).

    Returns:
        :class:`InMemoryVectorStore` для ``memory``;
        :class:`QdrantVectorStore` для ``qdrant``.

    Raises:
        ConfigurationError: неизвестное значение ``VECTOR_STORE`` или
            ``QDRANT_MODE`` (без fallback). Сообщение содержит только значение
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
        return _build_qdrant(source)
    raise ConfigurationError(
        f"unknown VECTOR_STORE {name!r}; expected one of: {MEMORY}, {QDRANT}"
    )
