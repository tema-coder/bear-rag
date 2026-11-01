"""Общая валидация скоупа и фильтрация точек для реализаций ``VectorStore``.

Модуль один для всех бэкендов (``InMemoryVectorStore`` сейчас,
``QdrantVectorStore`` в I3-T2): правило «фильтр без ``tenant_id``/``space_id``
не имеет права читать данные» не должно дублироваться в каждом адаптере
(M-01 ``docs/security-reports/security-I3-T1.md``).

Инварианты:

* ``check_filters`` вызывается **до** любого чтения хранилища; неполный скоуп —
  ``ConfigurationError`` с именем поля (fail-closed, а не «тихий» откат к
  session-scoped выдаче);
* ``matches`` — единственная функция фильтрации для in-memory бэкенда,
  повторяющая семантику payload-фильтра Qdrant (жёсткое равенство);
* ``check_payload`` проверяет минимум A.3 при ``upsert``; сообщение содержит
  только **имена** отсутствующих ключей, без значений payload (REQ-19).

Модуль зависит только от stdlib и ``rag_parser.core`` (TECH-9, REQ-24).
"""

from __future__ import annotations

from typing import Any, Final, Mapping, Sequence

from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import RetrievalFilters
from rag_parser.infrastructure.vector_store.schema import missing_required_keys

__all__ = ["SCOPE_FIELDS", "check_filters", "check_payload", "matches"]

#: Поля обязательного скоупа: без них выдача может стать межтенантной.
SCOPE_FIELDS: Final[tuple[str, ...]] = ("session_id", "tenant_id", "space_id")

#: Поля, которые сравниваются, если заданы (уровень детализации фильтра).
_OPTIONAL_FIELDS: Final[tuple[str, ...]] = ("document_id", "document_version")


def check_filters(filters: RetrievalFilters) -> None:
    """Валидирует обязательный скоуп ``session_id``/``tenant_id``/``space_id``.

    Args:
        filters: фильтры поиска из вызывающего слоя.

    Raises:
        ConfigurationError: поле отсутствует, не строка или пустое/whitespace.
            Сообщение содержит имя поля и значение скоупа (не payload и не
            текст документа).
    """
    for name in SCOPE_FIELDS:
        value = getattr(filters, name)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                f"RetrievalFilters.{name} is required and must be a non-empty "
                f"string; got {value!r}"
            )


def matches(payload: Mapping[str, Any], filters: RetrievalFilters) -> bool:
    """Проверяет точку против фильтров: жёсткое равенство по всем полям.

    Скоуп (``session_id``/``tenant_id``/``space_id``) сравнивается всегда:
    вызывающий обязан предварительно вызвать :func:`check_filters`, поэтому
    ``None`` в фильтре здесь невозможен. Отсутствующее поле в payload не
    совпадает ни с чем (fail-closed).
    """
    for name in SCOPE_FIELDS:
        if payload.get(name) != getattr(filters, name):
            return False
    for name in _OPTIONAL_FIELDS:
        expected = getattr(filters, name)
        if expected is not None and payload.get(name) != expected:
            return False
    block_types: Sequence[str] = filters.block_types
    if block_types and payload.get("block_type") not in block_types:
        return False
    return True


def check_payload(payload: Mapping[str, Any]) -> None:
    """Проверяет минимум A.3 перед записью точки в хранилище (L-03).

    Args:
        payload: payload точки (не мутируется).

    Raises:
        ConfigurationError: отсутствует обязательный ключ (``chunk_id``,
            ``document_id``, ``session_id``, ``sequence``, ``text``) или
            ``session_id`` не является непустой строкой.
    """
    missing = missing_required_keys(payload)
    if missing:
        names = ", ".join(sorted(missing))
        raise ConfigurationError(
            f"point payload is missing required keys (A.3): {names}"
        )
    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ConfigurationError(
            "point payload session_id is required and must be a non-empty string"
        )
