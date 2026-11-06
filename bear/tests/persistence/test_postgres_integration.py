"""Integration: миграции, contract и cascade на живом PostgreSQL.

Пропускается без ``BEAR_TEST_DATABASE_URL``. ВНИМАНИЕ: тест очищает схему
``public`` целевой БД (downgrade base), поэтому DSN должен указывать только
на выделенную тестовую базу. DSN не логируется.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os

import pytest

_DSN = os.getenv("BEAR_TEST_DATABASE_URL")
if not _DSN:
    pytest.skip(
        "set BEAR_TEST_DATABASE_URL to run PostgreSQL integration tests",
        allow_module_level=True,
    )
DSN: str = _DSN

# SQLAlchemy asyncio требует greenlet; без него integration невозможен.
if importlib.util.find_spec("greenlet") is None:  # pragma: no cover
    pytest.skip(
        "SQLAlchemy asyncio requires greenlet; install sqlalchemy[asyncio]",
        allow_module_level=True,
    )

pytestmark = pytest.mark.integration

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from bear.domain.entities import (
    Chunk,
    Document,
    Space,
    SpaceMembership,
    Tenant,
    User,
)
from bear.domain.enums import DocumentStatus, Role
from bear.infrastructure.persistence.postgresql.repositories import (
    build_postgres_repositories,
)
from bear.tests.persistence.persistence_contract import run_persistence_contract

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
MIGRATION_TABLES = {
    "tenants",
    "users",
    "spaces",
    "space_memberships",
    "stored_objects",
    "documents",
    "ingestion_jobs",
    "chunks",
    "space_retrieval_configs",
}
MIGRATION_INDEXES = {
    "ix_spaces_tenant",
    "ix_documents_space",
    "ux_documents_space_checksum",
    "ix_jobs_status_created",
    "ux_jobs_active",
    "ix_chunks_parent",
    "ix_chunks_doc",
    "ix_chunks_metadata",
}


def _alembic_config() -> Config:
    config = Config(os.path.join(ROOT, "alembic.ini"))
    config.set_main_option(
        "script_location",
        os.path.join(
            ROOT, "bear/infrastructure/persistence/postgresql/migrations"
        ),
    )
    config.set_main_option("sqlalchemy.url", DSN)
    return config


def _reset_and_upgrade() -> None:
    config = _alembic_config()
    command.downgrade(config, "base")
    command.upgrade(config, "head")


async def _assert_schema(engine) -> None:
    async with engine.connect() as connection:
        tables = {
            row[0]
            for row in await connection.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public'"
                )
            )
        }
        indexes = {
            row[0]
            for row in await connection.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public'"
                )
            )
        }
    assert MIGRATION_TABLES <= tables
    assert MIGRATION_INDEXES <= indexes


async def _run_contract_and_cascade(engine) -> None:
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        repos = build_postgres_repositories(session)
        await run_persistence_contract(repos)  # type: ignore[arg-type]

        # Cascade: tenant -> space -> membership/document -> chunk/job.
        tenant = Tenant(name="cascade-tenant")
        user = User(external_subject="cascade-subject")
        space = Space(tenant_id=tenant.id, name="cascade-space")
        document = Document(
            tenant_id=tenant.id,
            space_id=space.id,
            filename="cascade.pdf",
            size=1,
            checksum="cascade-checksum",
            status=DocumentStatus.UPLOADED,
        )
        membership = SpaceMembership(
            space_id=space.id, user_id=user.id, role=Role.USER
        )
        chunk = Chunk(
            document_id=document.id,
            sequence=1,
            text="cascade chunk",
            token_count=2,
        )
        await repos.tenant.create(tenant)
        await repos.user.create(user)
        await repos.space.create(space)
        await repos.membership.upsert(membership)
        await repos.document.create(document)
        await repos.chunk.create_many((chunk,))

        await session.execute(
            text("DELETE FROM tenants WHERE id = :tenant_id"),
            {"tenant_id": tenant.id},
        )
        await session.commit()

    async with factory() as session:
        for table, column, value in (
            ("spaces", "tenant_id", tenant.id),
            ("documents", "id", document.id),
            ("chunks", "document_id", document.id),
            ("space_memberships", "space_id", space.id),
        ):
            count = await session.scalar(
                text(f"SELECT count(*) FROM {table} WHERE {column} = :value"),
                {"value": value},
            )
            assert count == 0, (table, count)


def test_postgres_migrations_contract_and_cascade() -> None:
    _reset_and_upgrade()

    async def run() -> None:
        engine = create_async_engine(DSN, poolclass=NullPool)
        try:
            await _assert_schema(engine)
            await _run_contract_and_cascade(engine)
        finally:
            await engine.dispose()

    asyncio.run(run())
