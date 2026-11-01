"""Транспортные ошибки HTTP-контура (A.8, REQ-17, AC-6).

Тело любого ответа об ошибке в новом векторном контуре — строго два поля::

    {"detail": "<безопасный текст>", "error": "<машинный код>"}

Ни трейсбеков, ни ``str(exc)`` внешних библиотек, ни URL/ключей хранилища,
ни текста документа в тело не попадают (I-02, REQ-19). Обработчики
логируют только путь, код и тип исключения; сообщение исключения может
неявно содержать чувствительные данные (адрес Qdrant, фрагмент текста),
поэтому оно не используется ни в ответе, ни в логах.

Классы доменных ошибок регистрируются отдельными обработчиками, поэтому
роуты не оборачивают вызовы use case-ов в ``try/except``: исключение
поднимается до приложения и мапится здесь. Старые пути ``/api/parse``
продолжают пользоваться своими ``HTTPException``/``ErrorResponse`` — этот
модуль их не перехватывает.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag_parser.api.observability import (
    elapsed_ms,
    has_context,
    log_event,
    request_fields,
)
from rag_parser.core.config import settings
from rag_parser.core.errors import (
    ConfigurationError,
    InvalidQueryError,
    ModelUnavailableError,
    NoChunksError,
    TooManyChunksError,
    VectorStoreUnavailableError,
)

__all__ = [
    "ApiError",
    "api_error",
    "register_exception_handlers",
    "vector_store_errors",
]

logger = logging.getLogger(__name__)

#: Безопасные фиксированные тексты: не зависят от ``str(exc)`` и содержимого
#: запроса. Меняются только вместе с контрактом A.8.
_NO_CHUNKS_DETAIL = "Document has no chunks to index"
_INVALID_QUERY_DETAIL = "Invalid search query"
_VECTOR_STORE_DETAIL = "Vector store is unavailable"
_CONFIGURATION_DETAIL = "Service configuration error"
_INVALID_PARAMS_DETAIL = "Invalid request parameters"
_TOO_MANY_CHUNKS_DETAIL = "Document has too many chunks"


class ApiError(Exception):
    """Ошибка уровня транспорта с готовым HTTP-статусом и кодом.

    Поднимается роутами для случаев, которые не являются доменными ошибками
    use case-ов: неизвестный документ (404), невалидный UUID в пути (400).
    """

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def api_error(status_code: int, code: str, message: str) -> ApiError:
    """Создаёт :class:`ApiError` (сахар для ``raise api_error(...)``)."""
    return ApiError(status_code=status_code, code=code, message=message)


#: Доменные ошибки векторного контура: они уже имеют собственный маппинг
#: (400/503/500) и не должны перекрываться контекстом отказа хранилища.
_DOMAIN_ERRORS: tuple[type[BaseException], ...] = (
    ApiError,
    NoChunksError,
    TooManyChunksError,
    InvalidQueryError,
    ModelUnavailableError,
    ConfigurationError,
    VectorStoreUnavailableError,
)


@contextmanager
def vector_store_errors() -> Iterator[None]:
    """Граница векторного контура: непредвиденный отказ → 503 ``qdrant_unavailable``.

    Используется роутами вокруг обращений к use case-ам и хранилищу
    (``indexer.execute`` / ``searcher.execute`` / ``store.delete``/``stats``).
    Любое исключение, кроме доменных ошибок (``NoChunksError``,
    ``TooManyChunksError``, ``InvalidQueryError``, ``ModelUnavailableError``,
    ``ConfigurationError``, ``VectorStoreUnavailableError``), означает отказ
    внешнего компонента и переводится в :class:`VectorStoreUnavailableError`.

    Текст исходного исключения **не копируется** (I-02): он может содержать
    URL Qdrant или ключ. Исходное исключение сохраняется только в цепочке
    ``__cause__`` — обработчик логирует класс исключения, не сообщение.
    """
    try:
        yield
    except _DOMAIN_ERRORS:
        raise
    except Exception as exc:  # noqa: BLE001 - граница внешнего компонента
        raise VectorStoreUnavailableError(
            "vector store operation failed"
        ) from exc


def _body(detail: str, code: str) -> dict:
    """Единственная форма тела ошибки (A.8/REQ-17)."""
    return {"detail": detail, "error": code}


def _operation(path: str) -> str | None:
    """Операция векторного контура по пути запроса (REQ-19)."""
    if path.startswith("/api/index"):
        return "index"
    if path == "/api/search":
        return "search"
    return None


def _log_operation_failure(request: Request, code: str) -> None:
    """Эмитит ``index_failed``/``search_failed``, если роут уже начался.

    Контекст (``document_id``/``session_id`` и метка времени) выставляет
    роут через :func:`rag_parser.api.observability.remember`; для 404 он
    отсутствует, поэтому событие не пишется. В поля идёт только машинный
    код ошибки — ``str(exc)`` может содержать текст документа или адрес
    хранилища (I-02).
    """
    operation = _operation(request.url.path)
    if operation is None or not has_context(request):
        return
    log_event(
        f"{operation}_failed",
        **request_fields(
            request,
            error=code,
            duration_ms=elapsed_ms(request),
        ),
    )


async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    logger.warning(
        "api_error path=%s status=%d code=%s",
        request.url.path,
        exc.status_code,
        exc.code,
    )
    _log_operation_failure(request, exc.code)
    return JSONResponse(
        status_code=exc.status_code,
        content=_body(exc.message, exc.code),
    )


async def _handle_no_chunks(request: Request, exc: NoChunksError) -> JSONResponse:
    # Текст исключения может содержать id документа — в ответ и лог не идёт.
    logger.warning("no_chunks path=%s", request.url.path)
    _log_operation_failure(request, "no_chunks")
    return JSONResponse(
        status_code=400,
        content=_body(_NO_CHUNKS_DETAIL, "no_chunks"),
    )


async def _handle_too_many_chunks(
    request: Request, exc: TooManyChunksError
) -> JSONResponse:
    """413 ``too_many_chunks``: только числа, без текста и ``str(exc)`` (M-02)."""
    logger.warning(
        "too_many_chunks path=%s count=%d limit=%d",
        request.url.path,
        exc.count,
        exc.limit,
    )
    _log_operation_failure(request, "too_many_chunks")
    body = {
        **_body(_TOO_MANY_CHUNKS_DETAIL, "too_many_chunks"),
        "count": exc.count,
        "limit": exc.limit,
    }
    return JSONResponse(status_code=413, content=body)


async def _handle_invalid_query(
    request: Request, exc: InvalidQueryError
) -> JSONResponse:
    # Причина/длина есть в exc, но ответ получает краткую безопасную форму.
    logger.warning("invalid_query path=%s", request.url.path)
    _log_operation_failure(request, "invalid_query")
    return JSONResponse(
        status_code=400,
        content=_body(_INVALID_QUERY_DETAIL, "invalid_query"),
    )


async def _handle_model_unavailable(
    request: Request, exc: ModelUnavailableError
) -> JSONResponse:
    # I-02: ``str(exc)`` не выводится. Разрешены только role/model_name —
    # они не секреты и нужны оператору, чтобы понять, какую модель поднять.
    role = exc.role or "unknown"
    detail = f"model {role} is unavailable"
    if exc.model_name:
        detail = f"{detail} (model_name={exc.model_name})"
    logger.warning(
        "model_unavailable path=%s role=%s model=%s",
        request.url.path,
        role,
        exc.model_name or "",
    )
    _log_operation_failure(request, "model_unavailable")
    return JSONResponse(
        status_code=503,
        content=_body(detail, "model_unavailable"),
    )


async def _handle_vector_store_unavailable(
    request: Request, exc: VectorStoreUnavailableError
) -> JSONResponse:
    # Ни URL, ни ключа, ни str(exc): только тип исключения в лог.
    logger.warning(
        "vector_store_unavailable path=%s error=%s",
        request.url.path,
        type(exc).__name__,
    )
    # REQ-19: событие недоступности хранилища + провал самой операции.
    log_event(
        "qdrant_unavailable",
        collection=settings.QDRANT_COLLECTION,
        error_class=type(exc).__name__,
    )
    _log_operation_failure(request, "qdrant_unavailable")
    return JSONResponse(
        status_code=503,
        content=_body(_VECTOR_STORE_DETAIL, "qdrant_unavailable"),
    )


async def _handle_configuration(
    request: Request, exc: ConfigurationError
) -> JSONResponse:
    logger.warning(
        "configuration_error path=%s error=%s",
        request.url.path,
        type(exc).__name__,
    )
    _log_operation_failure(request, "configuration_error")
    return JSONResponse(
        status_code=500,
        content=_body(_CONFIGURATION_DETAIL, "configuration_error"),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Регистрирует маппинг доменных ошибок в тело A.8.

    Обработчики для конкретных классов имеют приоритет над общим
    ``Exception``-обработчиком приложения: Starlette ищет первый
    зарегистрированный класс по MRO исключения. ``RequestValidationError``
    и middleware не затрагиваются — старые роуты отвечают как раньше.
    """
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(NoChunksError, _handle_no_chunks)
    app.add_exception_handler(TooManyChunksError, _handle_too_many_chunks)
    app.add_exception_handler(InvalidQueryError, _handle_invalid_query)
    app.add_exception_handler(ModelUnavailableError, _handle_model_unavailable)
    app.add_exception_handler(
        VectorStoreUnavailableError, _handle_vector_store_unavailable
    )
    app.add_exception_handler(ConfigurationError, _handle_configuration)
