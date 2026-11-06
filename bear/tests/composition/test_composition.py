"""Composition root: профили, режимы, ensure_collection (REQ-B15)."""

from __future__ import annotations

import asyncio

import pytest

from bear.composition import build_services, collection_name
from bear.domain.entities import CollectionSpec
from bear.domain.errors import ConfigurationError
from bear.infrastructure.auth.authorization import AllowAllAuthorization
from bear.infrastructure.cache.memory import InMemoryCacheStore
from bear.infrastructure.config import BearSettings
from bear.infrastructure.messaging.memory import InMemoryStreamsPublisher
from bear.infrastructure.persistence.memory.repositories import InMemoryRepositories
from bear.infrastructure.storage.memory import InMemoryObjectStorage
from bear.infrastructure.vector.memory import InMemoryVectorIndex


def _stand(**overrides) -> BearSettings:
    values = {
        "profile": "stand",
        "acl_mode": "allow_all",
        "embedding_mode": "local",
        "sparse_mode": "local",
        "rerank_mode": "none",
    }
    values.update(overrides)
    return BearSettings(**values)


def test_stand_uses_memory_only(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("infrastructure must not be built in stand")

    monkeypatch.setattr("bear.composition._build_postgres", boom)
    monkeypatch.setattr("bear.composition._build_redis", boom)
    monkeypatch.setattr("bear.composition._build_qdrant", boom)
    monkeypatch.setattr(
        "bear.composition.MinioObjectStorage.from_settings",
        classmethod(lambda cls, settings: boom()),
    )

    async def scenario() -> None:
        services = await build_services(_stand())
        try:
            assert isinstance(services.repositories, InMemoryRepositories)
            assert isinstance(services.storage, InMemoryObjectStorage)
            assert isinstance(services.publisher, InMemoryStreamsPublisher)
            assert isinstance(services.cache, InMemoryCacheStore)
            assert isinstance(services.vector, InMemoryVectorIndex)
            assert isinstance(services.authorization, AllowAllAuthorization)
            assert services.collection_name.startswith("rag_stand_")
        finally:
            await services.aclose()

    asyncio.run(scenario())


def test_dev_works_on_stubs() -> None:
    async def scenario() -> None:
        services = await build_services(_stand(profile="dev"))
        try:
            assert isinstance(services.vector, InMemoryVectorIndex)
            assert services.reranker is None
        finally:
            await services.aclose()

    asyncio.run(scenario())


def test_prod_without_database_is_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        BearSettings(profile="prod", acl_mode="enforce")


def test_prod_without_qdrant_is_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="BEAR_QDRANT_URL"):
        BearSettings(
            profile="prod",
            acl_mode="enforce",
            database_url="postgresql://bear:secret@localhost/bear",
            s3_endpoint="127.0.0.1:9000",
            s3_access_key="bear",
            s3_secret_key="secret",
            redis_url="redis://localhost:6379/0",
        )


def test_unknown_profile_rejected_by_composition() -> None:
    settings = _stand()
    object.__setattr__(settings, "profile", "unknown")

    async def scenario() -> None:
        with pytest.raises(ConfigurationError):
            await build_services(settings)

    asyncio.run(scenario())


def test_ensure_collection_is_called_once(monkeypatch) -> None:
    calls = {"count": 0}

    class _CountingIndex(InMemoryVectorIndex):
        async def ensure_collection(self, spec: CollectionSpec) -> None:
            calls["count"] += 1
            await super().ensure_collection(spec)

    monkeypatch.setattr("bear.composition.InMemoryVectorIndex", _CountingIndex)

    async def scenario() -> None:
        services = await build_services(_stand())
        try:
            assert calls["count"] == 1
        finally:
            await services.aclose()

    asyncio.run(scenario())


def test_collection_name_prefixes() -> None:
    assert collection_name("stand", "a" * 64) == "rag_stand_" + "a" * 16
    assert collection_name("prod", "a" * 64) == "rag_" + "a" * 16
    assert collection_name("dev", "a" * 64) == "rag_" + "a" * 16


def test_config_hash_changes_with_chunking() -> None:
    async def hash_for(**overrides) -> str:
        services = await build_services(_stand(**overrides))
        try:
            return services.config_hash
        finally:
            await services.aclose()

    first = asyncio.run(hash_for())
    second = asyncio.run(hash_for(chunk_size=300, chunk_overlap=30))
    assert first != second


def test_prod_selects_infrastructure_adapters(monkeypatch) -> None:
    from bear.infrastructure.auth.authorization import AuthorizationService
    from bear.infrastructure.auth.dev import DevAuthenticationProvider
    from bear.infrastructure.cache.redis import RedisCacheStore
    from bear.infrastructure.messaging.redis_streams import RedisStreamsPublisher
    from bear.infrastructure.persistence.memory.repositories import (
        build_memory_repositories,
    )

    repositories = build_memory_repositories()

    def fake_postgres(settings):
        return repositories, None, None, None

    def fake_redis(settings):
        return object()

    def fake_qdrant(settings, spec: CollectionSpec):
        return InMemoryVectorIndex(spec.name, spec), object()

    monkeypatch.setattr("bear.composition._build_postgres", fake_postgres)
    monkeypatch.setattr("bear.composition._build_redis", fake_redis)
    monkeypatch.setattr("bear.composition._build_qdrant", fake_qdrant)
    monkeypatch.setattr(
        "bear.composition.MinioObjectStorage.from_settings",
        classmethod(lambda cls, settings: InMemoryObjectStorage()),
    )

    settings = BearSettings(
        profile="prod",
        acl_mode="enforce",
        auth_mode="dev",
        allow_dev_auth=True,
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

    async def scenario() -> None:
        services = await build_services(settings)
        try:
            assert isinstance(services.publisher, RedisStreamsPublisher)
            assert isinstance(services.cache, RedisCacheStore)
            assert isinstance(services.authentication, DevAuthenticationProvider)
            assert isinstance(services.authorization, AuthorizationService)
            assert services.collection_name.startswith("rag_")
        finally:
            await services.aclose()

    asyncio.run(scenario())


def _prod(**overrides) -> BearSettings:
    values = {
        "profile": "prod",
        "acl_mode": "enforce",
        "auth_mode": "oidc",
        "embedding_mode": "local",
        "sparse_mode": "local",
        "rerank_mode": "none",
        "database_url": "postgresql://bear:secret@localhost/bear",
        "qdrant_url": "http://127.0.0.1:6333",
        "s3_endpoint": "127.0.0.1:9000",
        "s3_access_key": "bear",
        "s3_secret_key": "secret",
        "redis_url": "redis://localhost:6379/0",
    }
    values.update(overrides)
    return BearSettings.model_validate(values)


def test_prod_rejects_dev_auth_without_explicit_flag() -> None:
    """M-3: prod не должен молча включать вход по X-User-Id."""

    with pytest.raises(ConfigurationError, match="auth_mode=oidc"):
        _prod(auth_mode="dev")


def test_prod_allows_dev_auth_with_explicit_setting() -> None:
    settings = _prod(auth_mode="dev", allow_dev_auth=True)
    assert settings.auth_mode == "dev"
    assert settings.allow_dev_auth is True


def test_prod_allows_dev_auth_with_env_flag(monkeypatch) -> None:
    monkeypatch.setenv("BEAR_ALLOW_DEV_AUTH", "1")
    monkeypatch.setenv("BEAR_DATABASE_URL", "postgresql://bear:secret@localhost/bear")
    monkeypatch.setenv("BEAR_QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("BEAR_S3_ENDPOINT", "127.0.0.1:9000")
    monkeypatch.setenv("BEAR_S3_ACCESS_KEY", "bear")
    monkeypatch.setenv("BEAR_S3_SECRET_KEY", "secret")
    monkeypatch.setenv("BEAR_REDIS_URL", "redis://localhost:6379/0")
    settings = BearSettings(
        profile="prod",
        acl_mode="enforce",
        auth_mode="dev",
        embedding_mode="local",
        sparse_mode="local",
        rerank_mode="none",
    )
    assert settings.allow_dev_auth is True


def test_allow_dev_auth_is_off_by_default() -> None:
    assert BearSettings.model_fields["allow_dev_auth"].default is False
    assert _prod().auth_mode == "oidc"


def test_composition_prod_rejects_dev_auth_even_if_validation_bypassed() -> None:
    settings = _prod(auth_mode="dev", allow_dev_auth=True)
    object.__setattr__(settings, "allow_dev_auth", False)

    async def scenario() -> None:
        with pytest.raises(ConfigurationError, match="auth_mode=oidc"):
            await build_services(settings)

    asyncio.run(scenario())
