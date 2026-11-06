"""Идемпотентный bootstrap dev/приёмки (REQ-B15).

Создаёт tenant, пользователя, space, membership и ``space_retrieval_config``.
Идентификаторы детерминированы (UUIDv5 от имён), поэтому повторный запуск
не создаёт дублей. В stdout печатаются ``space_id``, ``config_hash`` и
``collection``; секреты не печатаются.

Безопасность: в профиле ``prod`` роль по умолчанию — ``SPACE_ADMIN``;
создание ``SYSTEM_ADMIN`` требует явного согласия — ``allow_system_admin=True``
(CLI: ``--allow-prod-system-admin``) или ``BEAR_BOOTSTRAP_ALLOW_SYSTEM_ADMIN=1``.
Dev/stand сохраняют прежнее поведение (роль по умолчанию ``SYSTEM_ADMIN``).
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from uuid import UUID, uuid5

from bear.composition import Services, build_services
from bear.domain.entities import (
    Space,
    SpaceMembership,
    SpaceRetrievalConfig,
    Tenant,
    User,
)
from bear.domain.enums import Role
from bear.domain.errors import BearError, ConfigurationError, ConflictError
from bear.infrastructure.config import BearSettings

__all__ = ["BootstrapResult", "bootstrap", "main"]

_NAMESPACE = uuid5(UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff"), "bear-bootstrap")
_PROD_SYSTEM_ADMIN_FLAG = "BEAR_BOOTSTRAP_ALLOW_SYSTEM_ADMIN"
_CLI_SYSTEM_ADMIN_FLAG = "--allow-prod-system-admin"


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    tenant_id: UUID
    user_id: UUID
    space_id: UUID
    config_hash: str
    collection: str


async def bootstrap(
    services: Services,
    *,
    tenant_name: str | None = None,
    space_name: str | None = None,
    user_subject: str | None = None,
    user_email: str | None = None,
    user_display_name: str | None = None,
    role: Role | str | None = None,
    allow_system_admin: bool | None = None,
) -> BootstrapResult:
    """Создаёт/обновляет dev-граф; повторный вызов идемпотентен."""

    settings = services.settings
    profile = str(settings.profile).strip().lower()
    if allow_system_admin is None:
        allow_system_admin = _env_flag(_PROD_SYSTEM_ADMIN_FLAG)
    if role is None:
        role_value = Role.SPACE_ADMIN if profile == "prod" else Role.SYSTEM_ADMIN
    else:
        role_value = role if isinstance(role, Role) else Role(str(role))
    if (
        profile == "prod"
        and role_value is Role.SYSTEM_ADMIN
        and not allow_system_admin
    ):
        raise ConfigurationError(
            "bootstrap: SYSTEM_ADMIN is forbidden in prod without explicit "
            f"allow flag ({_PROD_SYSTEM_ADMIN_FLAG}=1 or "
            f"{_CLI_SYSTEM_ADMIN_FLAG})"
        )
    tenant_id = uuid5(_NAMESPACE, f"tenant:{tenant_name or settings.bootstrap_tenant_name}")
    user_id = uuid5(_NAMESPACE, f"user:{user_subject or settings.bootstrap_user_subject}")
    space_id = uuid5(_NAMESPACE, f"space:{space_name or settings.bootstrap_space_name}")

    repositories = services.repositories

    tenant = await repositories.tenant.get(tenant_id)
    if tenant is None:
        tenant = await _create_or_get(
            repositories.tenant.create,
            Tenant(id=tenant_id, name=tenant_name or settings.bootstrap_tenant_name),
            lambda: repositories.tenant.get(tenant_id),
        )

    user = await repositories.user.find_by_external_subject(
        user_subject or settings.bootstrap_user_subject
    )
    if user is None:
        user = await _create_or_get(
            repositories.user.create,
            User(
                id=user_id,
                external_subject=user_subject or settings.bootstrap_user_subject,
                email=user_email if user_email is not None else settings.bootstrap_user_email,
                display_name=(
                    user_display_name
                    if user_display_name is not None
                    else settings.bootstrap_user_display_name
                ),
                metadata={"role": role_value.value},
            ),
            lambda: repositories.user.get(user_id),
        )

    space = await repositories.space.get(space_id)
    if space is None:
        space = await _create_or_get(
            repositories.space.create,
            Space(
                id=space_id,
                tenant_id=tenant.id,
                name=space_name or settings.bootstrap_space_name,
            ),
            lambda: repositories.space.get(space_id),
        )

    membership = await repositories.membership.get(space.id, user.id)
    if membership is None or membership.role != role_value:
        await repositories.membership.upsert(
            SpaceMembership(
                space_id=space.id,
                user_id=user.id,
                role=role_value,
                permissions={},
            )
        )

    chunking_config = settings.chunking_config()
    existing = await repositories.retrieval_config.get(space.id)
    config = SpaceRetrievalConfig(
        space_id=space.id,
        chunking_config=chunking_config,
        dense_model_id=settings.dense_model_id,
        sparse_model_id=settings.sparse_model_id,
        rerank_model_id=settings.rerank_model_id,
        config_hash=services.config_hash,
        collection_name=services.collection_name,
    )
    unchanged = existing is not None and (
        dict(existing.chunking_config) == dict(config.chunking_config)
        and existing.dense_model_id == config.dense_model_id
        and existing.sparse_model_id == config.sparse_model_id
        and existing.rerank_model_id == config.rerank_model_id
        and existing.config_hash == config.config_hash
        and existing.collection_name == config.collection_name
    )
    if not unchanged:
        await repositories.retrieval_config.upsert(config)

    return BootstrapResult(
        tenant_id=tenant.id,
        user_id=user.id,
        space_id=space.id,
        config_hash=services.config_hash,
        collection=services.collection_name,
    )


async def _create_or_get(create, value, get):
    try:
        return await create(value)
    except ConflictError:
        existing = await get()
        if existing is None:
            raise
        return existing


async def _amain(*, allow_system_admin: bool | None = None) -> int:
    settings = BearSettings()
    services = await build_services(settings)
    try:
        result = await bootstrap(services, allow_system_admin=allow_system_admin)
    finally:
        await services.aclose()
    print(f"space_id={result.space_id}")
    print(f"config_hash={result.config_hash}")
    print(f"collection={result.collection}")
    return 0


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    allow_system_admin = True if _CLI_SYSTEM_ADMIN_FLAG in args else None
    try:
        return asyncio.run(_amain(allow_system_admin=allow_system_admin))
    except BearError as exc:
        print(f"error: {exc.code}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
