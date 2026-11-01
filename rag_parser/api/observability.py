"""Структурные логи векторного контура (REQ-19, AC-9, RISK-8, I4-T3).

Единственная точка эмиссии событий векторного контура. Правила жёсткие:

* **Событие — из фиксированного набора** :data:`EVENTS`. Опечатка в имени —
  ``ValueError`` на этапе разработки, а не тихий пропуск записи;
* **Только keyword-поля** из белого списка :data:`ALLOWED_FIELDS`. Никаких
  f-строк в сообщении: сообщение — это имя события, значения — отдельные
  ключи (REQ-19);
* **Денилист** :data:`DENYLIST`: текст документа, ``text_for_embedding``,
  query, Markdown, имя файла и любые секреты в лог не попадают. Ключ
  денилиста на верхнем уровне отбрасывается целиком, во вложенной структуре
  его значение заменяется на :data:`REDACTED`;
* **Успех — ``info``, ошибки — ``warning``**: уровень выводится из имени
  события (:data:`WARNING_EVENTS`), чтобы вызывающий код не мог «повысить»
  ошибку до info;
* **Безопасные значения**: строки ограничены :data:`MAX_STRING_LENGTH`,
  объекты домена заменяются именем типа — событие не может случайно
  сериализовать ``Chunk``/``ParsedDocument`` вместе с текстом.

Модуль использует ``structlog``, который уже настроен в
:func:`rag_parser.main.configure_logging`; при ``ImportError`` остаётся
stdlib-``logging``, поэтому модуль импортируется и без structlog.

Контекст запроса для обработчиков ошибок:

* :func:`remember` кладёт безопасные поля (``document_id``, ``session_id``,
  метку ``perf_counter``) в ``request.state``. Новый словарь создаётся на
  каждое обновление — существующие объекты запроса не мутируются;
* :func:`request_fields` отдаёт снимок этих полей для события;
* :func:`elapsed_ms` считает длительность от сохранённой метки времени.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping

try:  # structlog настроен в main.configure_logging; fallback — stdlib logging
    import structlog
except ImportError:  # pragma: no cover - structlog есть в зависимостях проекта
    structlog = None  # type: ignore[assignment]

__all__ = [
    "ALLOWED_FIELDS",
    "DENYLIST",
    "EVENTS",
    "MAX_STRING_LENGTH",
    "REDACTED",
    "WARNING_EVENTS",
    "elapsed_ms",
    "has_context",
    "log_event",
    "remember",
    "request_fields",
    "sanitize_fields",
]

#: Все события REQ-19. Других имён ``log_event`` не принимает.
EVENTS: frozenset[str] = frozenset(
    {
        "index_started",
        "index_finished",
        "index_failed",
        "search_started",
        "search_finished",
        "search_failed",
        "model_loaded",
        "qdrant_unavailable",
    }
)

#: События-ошибки: эмитятся на уровне ``warning``, остальные — ``info``.
WARNING_EVENTS: frozenset[str] = frozenset(
    {"index_failed", "search_failed", "qdrant_unavailable"}
)

#: Белый список ключей события. Всё остальное отбрасывается: событие не может
#: протащить произвольное поле (в том числе текст документа).
ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        # index / search
        "document_id",
        "session_id",
        "chunks",
        "indexed",
        "deleted",
        "embedded_batches",
        "sparse_batches",
        "duration_ms",
        "error",
        "top_k",
        "prefetch",
        "use_rerank",
        "hits",
        "embedding_ms",
        "sparse_ms",
        "search_ms",
        "rerank_ms",
        "total_ms",
        # model_loaded
        "role",
        "provider",
        "model_name",
        "revision",
        "device",
        "dtype",
        "loaded",
        # qdrant_unavailable
        "collection",
        "error_class",
    }
)

#: Денилист REQ-19: содержимое документа и секреты. Верхнеуровневый ключ из
#: этого набора не логируется никогда, вложенный — заменяется на REDACTED.
DENYLIST: frozenset[str] = frozenset(
    {
        "text",
        "text_for_embedding",
        "query",
        "markdown",
        "content",
        "filename",
        "api_key",
        "token",
        "hf_token",
        "authorization",
        "password",
        "secret",
        "qdrant_api_key",
    }
)

#: Значение-заглушка для денилиста во вложенных структурах.
REDACTED = "[redacted]"

#: Предел длины строкового значения события (защита от случайной вставки
#: текста документа под разрешённым ключом).
MAX_STRING_LENGTH = 120

#: Имя логгера: по нему события фильтруются в тестах и в эксплуатации.
LOGGER_NAME = "rag_parser.api.observability"

#: Ключ метки ``time.perf_counter()`` в контексте запроса. Начинается с ``_``,
#: поэтому в событие не попадает (внутренний ключ, не поле лога).
STARTED_KEY = "_started"

#: Атрибут ``request.state``, в котором лежит контекст событий.
_STATE_ATTR = "observability_fields"

_FALLBACK_LOGGER = logging.getLogger(LOGGER_NAME)


def _is_sensitive(key: str) -> bool:
    """Ключ из денилиста (сравнение без учёта регистра)."""
    return key.casefold() in DENYLIST


def _is_internal(key: str) -> bool:
    """Внутренний ключ контекста (``_started``) — в лог не идёт."""
    return key.startswith("_")


def _sanitize_value(value: Any) -> Any:
    """Безопасное представление значения события.

    Вложенные структуры чистятся рекурсивно, денилист заменяется на
    :data:`REDACTED`, строки усекаются, объекты домена не сериализуются.
    """
    if isinstance(value, Mapping):
        return {
            str(key): (
                REDACTED if _is_sensitive(str(key)) else _sanitize_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, str):
        if len(value) <= MAX_STRING_LENGTH:
            return value
        return value[:MAX_STRING_LENGTH] + "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    # Объект домена (Chunk, ParsedDocument, exception): только имя типа.
    return f"<{type(value).__name__}>"


def sanitize_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Возвращает новый словарь безопасных полей события.

    Исходный ``fields`` не изменяется (immutability): результат собирается
    в новый dict. Отбрасываются внутренние (``_*``) и денилист-ключи, а
    также всё, чего нет в белом списке :data:`ALLOWED_FIELDS`.
    """
    clean: dict[str, Any] = {}
    for key, value in fields.items():
        if not isinstance(key, str):
            continue
        if _is_internal(key) or _is_sensitive(key):
            continue
        if key not in ALLOWED_FIELDS:
            continue
        clean[key] = _sanitize_value(value)
    return clean


def _emit(event: str, fields: Mapping[str, Any]) -> None:
    """Пишет событие через structlog (или stdlib logging как fallback)."""
    if structlog is None:  # pragma: no cover - fallback без structlog
        _FALLBACK_LOGGER.info("%s %s", event, dict(fields))
        return
    level = "warning" if event in WARNING_EVENTS else "info"
    # Логгер запрашивается на каждое событие: прокси structlog не кеширует
    # цепочку процессоров, поэтому capture_logs в тестах видит запись.
    getattr(structlog.get_logger(LOGGER_NAME), level)(event, **fields)


def log_event(event: str, **fields: Any) -> None:
    """Эмитит структурное событие векторного контура (REQ-19).

    Args:
        event: имя события из :data:`EVENTS`.
        **fields: только keyword-поля; допустимые ключи — в
            :data:`ALLOWED_FIELDS`, остальные отбрасываются. Текст
            документа, query и секреты не логируются никогда.

    Raises:
        ValueError: событие отсутствует в :data:`EVENTS` (защита от опечаток).
    """
    if event not in EVENTS:
        raise ValueError(f"unknown observability event: {event!r}")
    _emit(event, sanitize_fields(fields))


def remember(request: Any, **fields: Any) -> None:
    """Сохраняет безопасные поля запроса для обработчиков ошибок.

    Пишет в ``request.state`` новый словарь (``{**old, **fields}``) —
    прежний снимок не мутируется.
    """
    current = getattr(request.state, _STATE_ATTR, None) or {}
    setattr(request.state, _STATE_ATTR, {**current, **fields})


def request_fields(request: Any, **extra: Any) -> dict[str, Any]:
    """Снимок контекста запроса, дополненный ``extra`` (новый словарь)."""
    stored = getattr(request.state, _STATE_ATTR, None) or {}
    return {**stored, **extra}


def has_context(request: Any) -> bool:
    """Есть ли у запроса сохранённый контекст события (роут его выставил)."""
    return bool(getattr(request.state, _STATE_ATTR, None))


def elapsed_ms(request: Any) -> float | None:
    """Длительность от :data:`STARTED_KEY` запроса, миллисекунды.

    ``None`` — метки нет (ошибка до начала операции, например 404).
    """
    stored = getattr(request.state, _STATE_ATTR, None) or {}
    started = stored.get(STARTED_KEY)
    if started is None:
        return None
    return round((time.perf_counter() - started) * 1000.0, 3)
