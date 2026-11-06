"""Общие хелперы API-тестов: dev-профиль на in-memory заглушках."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from bear.composition import Services, build_services
from bear.domain.entities import Space, SpaceMembership, Tenant, User
from bear.domain.enums import Role
from bear.infrastructure.config import BearSettings

__all__ = [
    "ApiContext",
    "build_context",
    "create_document",
    "settings",
]


def settings(**overrides) -> BearSettings:
    """Dev-профиль без внешних сервисов и загрузки весов."""

    values = {
        "profile": "dev",
        "acl_mode": "enforce",
        "embedding_mode": "local",
        "sparse_mode": "local",
        "rerank_mode": "none",
        "dense_model_id": "stub",
        "sparse_model_id": "lexical",
    }
    values.update(overrides)
    return BearSettings(**values)


@dataclass(frozen=True, slots=True)
class ApiContext:
    services: Services
    settings: BearSettings
    tenant: Tenant
    space: Space
    user: User
    admin: User
    outsider: User


async def _seed(services: Services) -> ApiContext:
    repositories = services.repositories
    tenant = Tenant(name="test-tenant")
    space = Space(tenant_id=tenant.id, name="test-space")
    user = User(external_subject="user@example.com")
    admin = User(
        external_subject="admin@example.com",
        metadata={"role": Role.SYSTEM_ADMIN.value},
    )
    outsider = User(external_subject="outsider@example.com")

    await repositories.tenant.create(tenant)
    await repositories.space.create(space)
    await repositories.user.create(user)
    await repositories.user.create(admin)
    await repositories.user.create(outsider)
    await repositories.membership.upsert(
        SpaceMembership(space_id=space.id, user_id=user.id, role=Role.USER)
    )
    await repositories.membership.upsert(
        SpaceMembership(space_id=space.id, user_id=admin.id, role=Role.SYSTEM_ADMIN)
    )
    return ApiContext(
        services=services,
        settings=services.settings,
        tenant=tenant,
        space=space,
        user=user,
        admin=admin,
        outsider=outsider,
    )


def build_context(**overrides) -> ApiContext:
    """Собирает Services на памяти и заводит tenant/space/пользователей."""

    current_settings = settings(**overrides)
    services = asyncio.run(build_services(current_settings))
    return asyncio.run(_seed(services))


async def create_document(
    services: Services,
    *,
    space: Space,
    owner: User,
    filename: str = "doc.txt",
    data: bytes = b"hello world",
):
    """Загружает документ через application-сервис (для тестов чтения/удаления)."""

    from bear.domain.dto import UploadRequest
    from bear.presentation.deps import build_upload_service

    service = build_upload_service(services)
    return await service.execute(
        owner,
        UploadRequest(
            space_id=space.id,
            filename=filename,
            mime_type="text/plain",
            size=len(data),
        ),
        data,
    )
