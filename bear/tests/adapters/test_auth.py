"""Auth/ACL: dev X-User-Id, OIDC stub, матрица ролей (REQ-B12)."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from bear.domain.entities import Document, Space, SpaceMembership, User
from bear.domain.enums import Role
from bear.domain.errors import ConfigurationError
from bear.infrastructure.auth.authorization import (
    AllowAllAuthorization,
    AuthorizationService,
)
from bear.infrastructure.auth.dev import DevAuthenticationProvider
from bear.infrastructure.auth.oidc import OidcAuthenticationProvider
from bear.infrastructure.persistence.memory.repositories import (
    build_memory_repositories,
)


def test_dev_auth_accepts_existing_uuid_and_rejects_garbage() -> None:
    async def scenario() -> None:
        repos = build_memory_repositories()
        user = User(external_subject="alice")
        await repos.user.create(user)
        provider = DevAuthenticationProvider(repos.user)
        assert (await provider.authenticate(str(user.id))).id == user.id
        assert await provider.authenticate("not-a-uuid") is None
        assert await provider.authenticate(str(uuid4())) is None
        assert await provider.authenticate("   ") is None

    asyncio.run(scenario())


def test_oidc_stub_fails_explicitly() -> None:
    async def scenario() -> None:
        with pytest.raises(ConfigurationError):
            await OidcAuthenticationProvider().authenticate("token")

    asyncio.run(scenario())


def _graph(role: Role):
    repos = build_memory_repositories()
    user = User(external_subject=f"user-{role.value}")
    tenant_id = uuid4()
    space = Space(tenant_id=tenant_id, name="space")
    document = Document(
        tenant_id=tenant_id,
        space_id=space.id,
        filename="doc.txt",
        owner_id=user.id,
    )
    return repos, user, space, document


def test_acl_matrix() -> None:
    async def scenario() -> None:
        repos, user, space, document = _graph(Role.USER)
        await repos.user.create(user)
        await repos.space.create(space)
        await repos.document.create(document)
        acl = AuthorizationService(repos.membership, repos.document)

        assert await acl.can_access_space(user, space.id) is False
        assert await acl.can_read_document(user, document.id) is False

        await repos.membership.upsert(
            SpaceMembership(space_id=space.id, user_id=user.id, role=Role.USER)
        )
        assert await acl.can_access_space(user, space.id) is True
        assert await acl.can_upload(user, space.id) is True
        assert await acl.can_search(user, space.id) is True
        assert await acl.can_read_document(user, document.id) is True
        assert await acl.can_delete_document(user, document.id) is True
        assert await acl.can_admin_space(user, space.id) is False
        assert await acl.can_admin_system(user) is False

        other = User(external_subject="other")
        await repos.user.create(other)
        await repos.membership.upsert(
            SpaceMembership(space_id=space.id, user_id=other.id, role=Role.SPACE_ADMIN)
        )
        assert await acl.can_delete_document(other, document.id) is True
        assert await acl.can_admin_space(other, space.id) is True
        assert await acl.can_read_document(other, uuid4()) is False

        admin = User(external_subject="admin", metadata={"role": "SYSTEM_ADMIN"})
        await repos.user.create(admin)
        assert await acl.can_admin_system(admin) is True
        assert await acl.can_access_space(admin, space.id) is True

    asyncio.run(scenario())


def test_allow_all_only_returns_true() -> None:
    async def scenario() -> None:
        acl = AllowAllAuthorization()
        user = User(external_subject="u")
        assert await acl.can_access_space(user, uuid4()) is True
        assert await acl.can_read_document(user, uuid4()) is True
        assert await acl.can_admin_system(user) is True

    asyncio.run(scenario())
