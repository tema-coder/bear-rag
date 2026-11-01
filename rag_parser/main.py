import logging
import sys
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag_parser.api.dependencies import supported_extensions
from rag_parser.api.errors import _INVALID_PARAMS_DETAIL, register_exception_handlers
from rag_parser.api.routes import router
from rag_parser.core.config import settings

API_VERSION = "1.0.0"


def configure_logging(level: Optional[str] = None) -> None:
    log_level = (level or settings.LOG_LEVEL or "INFO").upper()
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level, logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.dev.ConsoleRenderer(colors=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level, logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


configure_logging()
logger = structlog.get_logger(__name__)

app = FastAPI(
    title="Document Parser with Chunking",
    version=API_VERSION,
    description=(
        "Сервис парсинга документов различных форматов в Markdown "
        "с опциональным чанкингом."
    ),
)

# A.8/REQ-17: доменные ошибки векторного контура -> {"detail", "error"}.
register_exception_handlers(app)

#: L-02 (security-I4-T7): предел JSON-тела для векторного контура. `/api/parse`
#: и загрузки не затрагиваются — там действует ``MAX_FILE_SIZE_MB``.
JSON_BODY_LIMIT_BYTES = 1024 * 1024

#: Точные JSON-эндпоинты (``/api/index/{id}`` покрывается префиксом).
_JSON_BODY_PATHS = ("/api/index", "/api/search", "/api/models")


def _is_json_body_limited(path: str) -> bool:
    """Ограничен ли путь лимитом JSON-тела (``/api/index*``/search/models)."""
    return path in _JSON_BODY_PATHS or path.startswith("/api/index/")


@app.middleware("http")
async def limit_json_body(request: Request, call_next):
    """413 ``payload_too_large`` для больших тел JSON-эндпоинтов (L-02).

    Проверяется только объявленный ``Content-Length``: тело до лимита
    читается как обычно, а ``/api/parse``/multipart-загрузки не затрагиваются
    (REQ-13/REQ-17, A.8).
    """
    if _is_json_body_limited(request.url.path):
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                length = None
            if length is not None and length > JSON_BODY_LIMIT_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body is too large",
                        "error": "payload_too_large",
                    },
                )
    return await call_next(request)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(
        "request",
        method=request.method,
        path=request.url.path,
    )
    response = await call_next(request)
    logger.info(
        "response",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """400 ``invalid_params`` без тела запроса в логе (M-03, REQ-19).

    ``exc.errors()`` в pydantic v2 содержит ключ ``input`` с сырым значением
    (в т.ч. текст query), поэтому в лог уходят только ``loc``/``type``/``msg``.
    """
    safe_errors = [
        {
            "loc": list(error.get("loc", ())),
            "type": str(error.get("type", "")),
            "msg": str(error.get("msg", "")),
        }
        for error in exc.errors()
    ]
    logger.warning(
        "validation_error", path=request.url.path, errors=safe_errors
    )
    return JSONResponse(
        status_code=400,
        content={"detail": _INVALID_PARAMS_DETAIL, "error": "invalid_params"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Последний рубеж: тело без ``str(exc)``, лог без текста исключения.

    I-02/REQ-19: сообщение внешней библиотеки может содержать URL Qdrant,
    ключ или фрагмент документа. В ответ уходит фиксированный текст, в лог —
    только класс исключения.
    """
    logger.error(
        "unhandled_error",
        path=request.url.path,
        error_class=type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": "internal_error"},
    )


app.include_router(router)


@app.get("/", tags=["meta"])
async def root() -> dict:
    return {
        "name": "Document Parser with Chunking",
        "version": API_VERSION,
        "docs": "/docs",
        "supported_extensions": supported_extensions(),
    }
