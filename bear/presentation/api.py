"""Фабрика FastAPI-приложения BEAR (REQ-B13).

``create_app`` собирает HTTP-слой: CORS только для loopback, trace-id
middleware, единый конверт ошибок и роуты Приложения G. Если ``Services``
не переданы (тесты/embedding), граф строится в lifespan по ``BEAR_PROFILE``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from bear.infrastructure.config import BearSettings
from bear.presentation.errors import (
    TRACE_HEADER,
    normalize_trace_id,
    register_exception_handlers,
)
from bear.presentation.routes import router

if TYPE_CHECKING:  # pragma: no cover - только для типов
    from bear.composition import Services

__all__ = ["LOOPBACK_ORIGIN_REGEX", "create_app"]

LOOPBACK_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_app(
    *,
    services: Services | None = None,
    settings: BearSettings | None = None,
    readiness_check: Callable[[Any], Any] | None = None,
) -> FastAPI:
    """Создаёт приложение; ``services`` можно подставить в тестах."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_services = False
        if app.state.services is None:
            from bear.composition import build_services

            current_settings = app.state.settings or BearSettings()
            app.state.settings = current_settings
            app.state.services = await build_services(current_settings)
            owns_services = True
        try:
            yield
        finally:
            if owns_services and app.state.services is not None:
                await app.state.services.aclose()

    app = FastAPI(
        title="BEAR API",
        version="1.0.0",
        description="Прод-срез BEAR: документы, гибридный поиск, модели.",
        lifespan=lifespan,
    )
    app.state.services = services
    app.state.settings = settings or (services.settings if services is not None else None)
    app.state.readiness_check = readiness_check

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOOPBACK_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[TRACE_HEADER],
        max_age=600,
    )

    @app.middleware("http")
    async def _trace_id(request, call_next):  # type: ignore[no-untyped-def]
        trace_id = normalize_trace_id(request.headers.get(TRACE_HEADER))
        request.state.trace_id = trace_id
        response = await call_next(request)
        response.headers[TRACE_HEADER] = trace_id
        return response

    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
"""ASGI-приложение по умолчанию (``uvicorn bear.presentation.api:app``)."""
