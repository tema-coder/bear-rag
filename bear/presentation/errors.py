"""Доменные ошибки → HTTP и единый конверт (Приложение G).

Правила:

* тело ошибки — ``{"error": {"code", "message", "trace_id"}}``;
* ``trace_id`` дублируется в заголовке ``X-Trace-Id``;
* в ответ не попадают traceback, URL хранилищ, ключи и тексты документов;
* для 5xx/503 сообщение всегда фиксированное, чтобы не утекали детали.
"""

from __future__ import annotations

import re
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from bear.domain.errors import (
    BearError,
    ConfigurationError,
    ConflictError,
    DiagnosticsForbiddenError,
    ModelUnavailableError,
    NotFoundError,
    ObjectStorageUnavailableError,
    PermissionDeniedError,
    ValidationError,
    VectorStoreUnavailableError,
)

__all__ = [
    "PayloadTooLargeError",
    "UnauthorizedError",
    "error_response",
    "register_exception_handlers",
    "trace_id_for",
]

TRACE_HEADER = "X-Trace-Id"
_TRACE_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

_DEFAULT_MESSAGES = {
    400: "Bad request",
    401: "Authentication required",
    403: "Forbidden",
    404: "Not found",
    409: "Conflict",
    413: "Payload too large",
    422: "Request validation failed",
    500: "Internal server error",
    503: "Service unavailable",
}

_HTTP_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    422: "validation_error",
    500: "internal_error",
    503: "service_unavailable",
}


class UnauthorizedError(BearError):
    """Нет валидного токена/пользователя (HTTP 401)."""

    code = "unauthorized"


class PayloadTooLargeError(BearError):
    """Тело запроса превышает лимит (HTTP 413)."""

    code = "payload_too_large"


def trace_id_for(request: Request) -> str:
    """Возвращает trace_id middleware или генерирует новый."""

    value = getattr(request.state, "trace_id", None)
    if isinstance(value, str) and _TRACE_PATTERN.fullmatch(value):
        return value
    return uuid4().hex


def normalize_trace_id(value: str | None) -> str:
    """Безопасный trace_id: принимаем только короткие ASCII-идентификаторы."""

    if isinstance(value, str) and _TRACE_PATTERN.fullmatch(value.strip()):
        return value.strip()
    return uuid4().hex


def _status_for(exc: BearError) -> int:
    if isinstance(exc, DiagnosticsForbiddenError):
        return 403
    if isinstance(exc, UnauthorizedError):
        return 401
    if isinstance(exc, PayloadTooLargeError):
        return 413
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, PermissionDeniedError):
        return 403
    if isinstance(exc, ConflictError):
        return 409
    if isinstance(exc, (ValidationError, ConfigurationError)):
        return 400
    if isinstance(
        exc,
        (ModelUnavailableError, VectorStoreUnavailableError, ObjectStorageUnavailableError),
    ):
        return 503
    return 500


def _error_body(
    *,
    code: str,
    message: str,
    trace_id: str,
) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message, "trace_id": trace_id}}


def _json_error(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str | None = None,
) -> JSONResponse:
    trace_id = trace_id_for(request)
    safe_message = message or _DEFAULT_MESSAGES.get(status_code, "Error")
    headers = {TRACE_HEADER: trace_id}
    if status_code == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        status_code=status_code,
        content=_error_body(code=code, message=safe_message, trace_id=trace_id),
        headers=headers,
    )


def error_response(request: Request, exc: Exception) -> JSONResponse:
    """Преобразует доменную/HTTP-ошибку в единый конверт."""

    if isinstance(exc, StarletteHTTPException):
        status_code = int(exc.status_code)
        code = _HTTP_CODES.get(status_code, "http_error")
        detail = _DEFAULT_MESSAGES.get(status_code)
        return _json_error(request, status_code=status_code, code=code, message=detail)

    if isinstance(exc, RequestValidationError):
        return _json_error(
            request,
            status_code=422,
            code="validation_error",
            message=_DEFAULT_MESSAGES[422],
        )

    if isinstance(exc, BearError):
        status_code = _status_for(exc)
        message: str | None
        if status_code >= 500:
            # Никаких деталей внешних систем (URL, ключи, DSN) в теле.
            message = _DEFAULT_MESSAGES.get(status_code, "Internal server error")
        else:
            message = str(exc).strip() or _DEFAULT_MESSAGES.get(status_code)
        return _json_error(
            request,
            status_code=status_code,
            code=exc.code or _HTTP_CODES.get(status_code, "error"),
            message=message,
        )

    # Непредвиденная ошибка: фиксированный текст, без traceback и деталей.
    return _json_error(
        request,
        status_code=500,
        code="internal_error",
        message=_DEFAULT_MESSAGES[500],
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Регистрирует обработчики на приложении."""

    @app.exception_handler(BearError)
    async def _bear_error(request: Request, exc: BearError) -> JSONResponse:
        return error_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_response(request, exc)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return error_response(request, exc)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        return error_response(request, exc)
