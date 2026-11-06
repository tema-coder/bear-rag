"""Bootstrap dev-графа идемпотентен (REQ-B15, AC-6)."""

from __future__ import annotations

import asyncio

import pytest

from bear.composition import build_services
from bear.domain.enums import Role
from bear.infrastructure.config import BearSettings
from bear.scripts import bootstrap as bootstrap_module
from bear.scripts.bootstrap import bootstrap


def _settings() -> BearSettings:
    return BearSettings(
        profile="dev",
        acl_mode="enforce",
        embedding_mode="local",
        sparse_mode="local",
        rerank_mode="none",
    )


def test_bootstrap_twice_creates_no_duplicates() -> None:
    async def scenario() -> None:
        services = await build_services(_settings())
        try:
            first = await bootstrap(services)
            second = await bootstrap(services)
            assert first == second
            assert first.space_id == second.space_id
            assert first.config_hash == second.config_hash
            assert first.collection == second.collection

            repos = services.repositories
            assert len(repos.tenant._items) == 1
            assert len(repos.user._items) == 1
            assert len(repos.space._items) == 1
            assert len(repos.membership._items) == 1
            assert len(repos.retrieval_config._items) == 1

            membership = await repos.membership.get(first.space_id, first.user_id)
            assert membership is not None
            assert membership.role is Role.SYSTEM_ADMIN
            config = await repos.retrieval_config.get(first.space_id)
            assert config is not None
            assert config.collection_name == first.collection
        finally:
            await services.aclose()

    asyncio.run(scenario())


def test_bootstrap_cli_prints_ids(capsys, monkeypatch) -> None:
    monkeypatch.setenv("BEAR_PROFILE", "stand")
    monkeypatch.setenv("BEAR_ACL_MODE", "allow_all")
    monkeypatch.setenv("BEAR_RERANK_MODE", "none")
    monkeypatch.setenv("BEAR_DATABASE_URL", "")
    monkeypatch.setenv("BEAR_REDIS_URL", "")
    monkeypatch.setenv("BEAR_S3_ENDPOINT", "")
    monkeypatch.setenv("BEAR_QDRANT_URL", "")

    assert bootstrap_module.main() == 0
    out = capsys.readouterr().out
    assert "space_id=" in out
    assert "config_hash=" in out
    assert "collection=" in out
    assert "secret" not in out.lower()


def _prod_services():
    """Prod-настройки без сборки PG/Redis/MinIO (только bootstrap-контракт)."""

    from types import SimpleNamespace
    from typing import cast

    from bear.composition import Services
    from bear.infrastructure.persistence.memory.repositories import (
        build_memory_repositories,
    )

    settings = BearSettings(
        profile="prod",
        acl_mode="enforce",
        auth_mode="oidc",
        embedding_mode="local",
        sparse_mode="local",
        rerank_mode="none",
        database_url="postgresql://bear:secret@localhost/bear",
        qdrant_url="http://127.0.0.1:6333",
        s3_endpoint="127.0.0.1:9000",
        s3_access_key="bear",
        s3_secret_key="secret",
        redis_url="redis://localhost:6379/0",
    )
    stub = SimpleNamespace(
        settings=settings,
        repositories=build_memory_repositories(),
        config_hash="a" * 64,
        collection_name="rag_" + "a" * 16,
    )
    return cast(Services, stub)


def test_prod_bootstrap_default_role_is_not_system_admin() -> None:
    async def scenario() -> None:
        services = _prod_services()
        result = await bootstrap(services)
        repositories = services.repositories
        user = await repositories.user.get(result.user_id)
        assert user is not None
        assert user.metadata["role"] == Role.SPACE_ADMIN.value
        membership = await repositories.membership.get(result.space_id, result.user_id)
        assert membership is not None
        assert membership.role is Role.SPACE_ADMIN

    asyncio.run(scenario())


def test_prod_bootstrap_refuses_system_admin_without_flag() -> None:
    from bear.domain.errors import ConfigurationError

    async def scenario() -> None:
        services = _prod_services()
        with pytest.raises(ConfigurationError, match="SYSTEM_ADMIN"):
            await bootstrap(services, role=Role.SYSTEM_ADMIN)
        assert services.repositories.user._items == {}

    asyncio.run(scenario())


def test_prod_bootstrap_allows_system_admin_with_explicit_flag() -> None:
    async def scenario() -> None:
        services = _prod_services()
        result = await bootstrap(
            services, role=Role.SYSTEM_ADMIN, allow_system_admin=True
        )
        membership = await services.repositories.membership.get(
            result.space_id, result.user_id
        )
        assert membership is not None
        assert membership.role is Role.SYSTEM_ADMIN

    asyncio.run(scenario())


def test_prod_bootstrap_allows_system_admin_with_env_flag(monkeypatch) -> None:
    monkeypatch.setenv("BEAR_BOOTSTRAP_ALLOW_SYSTEM_ADMIN", "1")

    async def scenario() -> None:
        services = _prod_services()
        result = await bootstrap(services, role=Role.SYSTEM_ADMIN)
        membership = await services.repositories.membership.get(
            result.space_id, result.user_id
        )
        assert membership is not None
        assert membership.role is Role.SYSTEM_ADMIN

    asyncio.run(scenario())
