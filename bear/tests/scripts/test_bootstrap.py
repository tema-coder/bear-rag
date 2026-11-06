"""Bootstrap dev-графа идемпотентен (REQ-B15, AC-6)."""

from __future__ import annotations

import asyncio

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
