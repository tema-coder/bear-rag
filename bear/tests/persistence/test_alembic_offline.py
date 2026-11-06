"""Unit: offline-генерация SQL Alembic без подключения к PostgreSQL."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

ROOT = Path(__file__).resolve().parents[3]

EXPECTED_TABLES = (
    "tenants",
    "users",
    "spaces",
    "space_memberships",
    "stored_objects",
    "documents",
    "ingestion_jobs",
    "chunks",
    "space_retrieval_configs",
)

EXPECTED_INDEXES = (
    "ix_spaces_tenant",
    "ix_documents_space",
    "ux_documents_space_checksum",
    "ix_jobs_status_created",
    "ux_jobs_active",
    "ix_chunks_parent",
    "ix_chunks_doc",
    "ix_chunks_metadata",
)


def _run_offline_upgrade() -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("BEAR_DATABASE_URL", None)
    return subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_alembic_offline_upgrade_generates_full_schema() -> None:
    result = _run_offline_upgrade()

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    sql = result.stdout
    assert "CREATE EXTENSION IF NOT EXISTS \"pgcrypto\"" in sql
    for table in EXPECTED_TABLES:
        assert f"CREATE TABLE {table} (" in sql, table
    for index in EXPECTED_INDEXES:
        assert index in sql, index
    assert "WHERE deleted_at IS NULL" in sql
    assert "WHERE status IN ('QUEUED','PROCESSING')" in sql


def test_revision_chain_is_linear() -> None:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option(
        "script_location",
        str(ROOT / "bear/infrastructure/persistence/postgresql/migrations"),
    )
    script = ScriptDirectory.from_config(config)

    assert script.get_heads() == ["0003"]
    assert script.get_revision("0001").down_revision is None
    assert script.get_revision("0002").down_revision == "0001"
    assert script.get_revision("0003").down_revision == "0002"
