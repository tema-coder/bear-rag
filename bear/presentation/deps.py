# ruff: noqa: B008 - Depends() в аргументах — идиома FastAPI
"""FastAPI-зависимости BEAR (REQ-B13/B12).

``get_settings``/``get_services`` отдают собранный composition root,
``get_current_user`` аутентифицирует запрос, ``require_space_access`` и
``require_admin`` реализуют ACL-гейты до вызова application-сервисов.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from fastapi import Depends, Header, Request

from bear.application.delete_document import DeleteDocumentService
from bear.application.get_document import GetDocumentService
from bear.application.get_original import GetOriginalDocumentService
from bear.application.search import SearchService
from bear.application.upload_document import UploadDocumentService
from bear.domain.dto import RetrievalScope
from bear.domain.entities import User
from bear.domain.errors import PermissionDeniedError
from bear.infrastructure.config import BearSettings
from bear.presentation.errors import UnauthorizedError

if TYPE_CHECKING:  # pragma: no cover - только для типов
    from bear.composition import Services

__all__ = [
    "build_delete_service",
    "build_get_document_service",
    "build_get_original_service",
    "build_search_service",
    "build_upload_service",
    "check_readiness",
    "get_current_user",
    "get_services",
    "get_settings",
    "require_admin",
    "require_space_access",
]

READINESS_KEYS = ("postgres", "qdrant", "redis", "s3")


def get_settings(request: Request) -> BearSettings:
    settings = getattr(request.app.state, "settings", None)
    if not isinstance(settings, BearSettings):
        from bear.domain.errors import ConfigurationError

        raise ConfigurationError("application settings are not configured")
    return settings


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        from bear.domain.errors import ConfigurationError

        raise ConfigurationError("application services are not configured")
    return services


def _extract_token(
    authorization: str | None,
    x_user_id: str | None,
) -> str | None:
    if isinstance(authorization, str) and authorization.strip():
        scheme, _, value = authorization.strip().partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
        return authorization.strip()
    if isinstance(x_user_id, str) and x_user_id.strip():
        return x_user_id.strip()
    return None


async def get_current_user(
    services: Services = Depends(get_services),
    authorization: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
) -> User:
    """401, если токен отсутствует или не соответствует пользователю."""

    token = _extract_token(authorization, x_user_id)
    if token is None:
        raise UnauthorizedError("authentication required")
    user = await services.authentication.authenticate(token)
    if user is None:
        raise UnauthorizedError("invalid authentication token")
    return user


async def require_space_access(
    space_id: UUID,
    user: User = Depends(get_current_user),
    services: Services = Depends(get_services),
) -> User:
    """403, если у пользователя нет membership в space (REQ-B12)."""

    if not await services.authorization.can_access_space(user, space_id):
        raise PermissionDeniedError("space access is forbidden")
    return user


async def require_admin(
    user: User = Depends(get_current_user),
    services: Services = Depends(get_services),
) -> User:
    """403, если пользователь не SYSTEM_ADMIN."""

    if not await services.authorization.can_admin_system(user):
        raise PermissionDeniedError("admin access is forbidden")
    return user


# ---------------------------------------------------------------------------
# Сборка application-сервисов из composition root
# ---------------------------------------------------------------------------


def build_upload_service(services: Services) -> UploadDocumentService:
    repositories: Any = services.repositories
    return UploadDocumentService(
        repositories.document,
        repositories.job,
        services.storage,
        repositories.space,
        services.authorization,
        services.publisher,
        services.settings,
        objects=getattr(repositories, "object", None),
        cache=services.cache,
    )


def build_get_document_service(services: Services) -> GetDocumentService:
    return GetDocumentService(services.repositories.document, services.authorization)


def build_delete_service(services: Services) -> DeleteDocumentService:
    repositories: Any = services.repositories
    return DeleteDocumentService(
        repositories.document,
        repositories.chunk,
        services.vector,
        services.storage,
        services.authorization,
        objects=getattr(repositories, "object", None),
    )


def build_get_original_service(services: Services) -> GetOriginalDocumentService:
    return GetOriginalDocumentService(
        services.repositories.document,
        services.storage,
        services.authorization,
        services.settings,
        objects=getattr(services.repositories, "object", None),
    )


def build_search_service(services: Services) -> SearchService:
    return SearchService(
        embedding=services.embedding,
        sparse=services.sparse,
        reranker=services.reranker,
        index=services.vector,
        chunks=services.repositories.chunk,
        auth=services.authorization,
        config_repo=services.repositories.retrieval_config,
        resolver=services.resolver,
        settings=services.settings,
    )


# ---------------------------------------------------------------------------
# Readiness (/readyz)
# ---------------------------------------------------------------------------


async def check_readiness(services: Services) -> dict[str, str]:
    """Проверяет PG/Qdrant/Redis/S3; возвращает статус каждого компонента."""

    probes = {
        "postgres": _probe_postgres(services),
        "qdrant": _probe_qdrant(services),
        "redis": _probe_redis(services),
        "s3": _probe_s3(services),
    }
    names = tuple(probes)
    results = await asyncio.gather(*probes.values(), return_exceptions=True)
    checks: dict[str, str] = {}
    for name, result in zip(names, results, strict=True):
        checks[name] = "unavailable" if isinstance(result, BaseException) else "ok"
    return checks


async def _probe_postgres(services: Services) -> None:
    session = getattr(services, "session", None)
    if session is None:
        # dev/stand: PostgreSQL не используется.
        return
    from sqlalchemy import text

    await session.execute(text("SELECT 1"))


async def _probe_qdrant(services: Services) -> None:
    scope = RetrievalScope(
        tenant_id=str(uuid4()),
        space_id=str(uuid4()),
    )
    await services.vector.stats(scope)


async def _probe_redis(services: Services) -> None:
    await services.cache.get("bear:readyz")


async def _probe_s3(services: Services) -> None:
    storage: Any = services.storage
    client = getattr(storage, "_client", None)
    if client is None:
        # InMemoryObjectStorage в dev/stand.
        return
    bucket = getattr(storage, "_bucket", None)
    if not isinstance(bucket, str) or not bucket:
        raise RuntimeError("s3 bucket is not configured")
    exists = await asyncio.to_thread(client.bucket_exists, bucket)
    if not exists:
        raise RuntimeError("s3 bucket is unavailable")
