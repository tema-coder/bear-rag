"""initial BEAR schema (Appendix D.1)

Revision ID: 0001
Revises:
Create Date: 2026-11-06
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JSON_EMPTY = sa.text("'{}'::jsonb")
_NOW = sa.text("now()")
_UUID_DEFAULT = sa.text("gen_random_uuid()")


def upgrade() -> None:
    op.execute('CREATE EXTENSION IF NOT EXISTS "pgcrypto"')

    op.create_table(
        "tenants",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
    )

    op.create_table(
        "users",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column("external_subject", sa.String(255), nullable=False, unique=True),
        sa.Column("email", sa.String(320), nullable=True),
        sa.Column("display_name", sa.String(255), nullable=True),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
    )

    op.create_table(
        "spaces",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column(
            "tenant_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
    )
    op.create_index("ix_spaces_tenant", "spaces", ["tenant_id"])

    op.create_table(
        "space_memberships",
        sa.Column(
            "space_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("spaces.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("role", sa.String(32), nullable=False),
        sa.Column(
            "permissions",
            postgresql.JSONB,
            nullable=False,
            server_default=_JSON_EMPTY,
        ),
        sa.CheckConstraint(
            "role IN ('USER','SPACE_ADMIN','SYSTEM_ADMIN')",
            name="ck_space_memberships_role",
        ),
    )

    op.create_table(
        "stored_objects",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column("object_key", sa.String(1024), nullable=False, unique=True),
        sa.Column("mime_type", sa.String(255), nullable=True),
        sa.Column("size", sa.BigInteger, nullable=False),
        sa.Column("checksum", sa.String(128), nullable=True),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
        sa.CheckConstraint("size >= 0", name="ck_stored_objects_size"),
    )

    op.create_table(
        "documents",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column(
            "tenant_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "space_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("spaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "owner_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id"),
            nullable=True,
        ),
        sa.Column(
            "original_object_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("stored_objects.id"),
            nullable=True,
        ),
        sa.Column("filename", sa.String(512), nullable=False),
        sa.Column("mime_type", sa.String(255), nullable=True),
        sa.Column("size", sa.BigInteger, nullable=False),
        sa.Column("checksum", sa.String(128), nullable=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("version", sa.Integer, nullable=False, server_default=sa.text("1")),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column("deleted_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
        sa.CheckConstraint(
            "status IN ('UPLOADING','UPLOADED','PROCESSING','READY','FAILED')",
            name="ck_documents_status",
        ),
        sa.CheckConstraint("version > 0", name="ck_documents_version"),
        sa.CheckConstraint("size >= 0", name="ck_documents_size"),
    )
    op.execute(
        "CREATE INDEX ix_documents_space "
        "ON documents (tenant_id, space_id, created_at DESC)"
    )
    op.create_index(
        "ux_documents_space_checksum",
        "documents",
        ["space_id", "checksum"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
    )

    op.create_table(
        "ingestion_jobs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("document_version", sa.Integer, nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("priority", sa.Integer, nullable=False, server_default=sa.text("1")),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column("started_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("finished_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("error", sa.Text, nullable=True),
        sa.Column("attempts", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("worker_id", sa.String(128), nullable=True),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
        sa.CheckConstraint(
            "status IN ('QUEUED','PROCESSING','COMPLETED','FAILED')",
            name="ck_ingestion_jobs_status",
        ),
    )
    op.create_index("ix_jobs_status_created", "ingestion_jobs", ["status", "created_at"])
    op.create_index(
        "ux_jobs_active",
        "ingestion_jobs",
        ["document_id", "document_version"],
        unique=True,
        postgresql_where=sa.text("status IN ('QUEUED','PROCESSING')"),
    )

    op.create_table(
        "chunks",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=_UUID_DEFAULT,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("document_version", sa.Integer, nullable=False),
        sa.Column("sequence", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("token_count", sa.Integer, nullable=False),
        sa.Column("text_for_embedding", sa.Text, nullable=True),
        sa.Column("parent_id", sa.String(128), nullable=True),
        sa.Column(
            "parent_kind",
            sa.String(16),
            nullable=False,
            server_default=sa.text("'none'"),
        ),
        sa.Column(
            "chunk_order", sa.Integer, nullable=False, server_default=sa.text("0")
        ),
        sa.Column("breadcrumb", sa.Text, nullable=True),
        sa.Column(
            "block_type",
            sa.String(16),
            nullable=False,
            server_default=sa.text("'text'"),
        ),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=_JSON_EMPTY),
        sa.CheckConstraint("token_count >= 0", name="ck_chunks_token_count"),
        sa.CheckConstraint(
            "parent_kind IN ('section','document','none')",
            name="ck_chunks_parent_kind",
        ),
        sa.CheckConstraint(
            "block_type IN ('text','table','image')",
            name="ck_chunks_block_type",
        ),
        sa.UniqueConstraint(
            "document_id",
            "document_version",
            "sequence",
            name="uq_chunks_document_version_sequence",
        ),
    )
    op.create_index(
        "ix_chunks_parent",
        "chunks",
        ["document_id", "document_version", "parent_id", "chunk_order"],
    )
    op.create_index(
        "ix_chunks_doc",
        "chunks",
        ["document_id", "document_version", "sequence"],
    )
    op.create_index(
        "ix_chunks_metadata",
        "chunks",
        ["metadata"],
        postgresql_using="gin",
    )

    op.create_table(
        "space_retrieval_configs",
        sa.Column(
            "space_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("spaces.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("chunking_config", postgresql.JSONB, nullable=False),
        sa.Column("dense_model_id", sa.String(128), nullable=False),
        sa.Column("sparse_model_id", sa.String(128), nullable=False),
        sa.Column("rerank_model_id", sa.String(128), nullable=True),
        sa.Column("config_hash", sa.CHAR(64), nullable=False),
        sa.Column("collection_name", sa.String(255), nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=_NOW,
        ),
    )


def downgrade() -> None:
    op.drop_table("space_retrieval_configs")
    op.drop_index("ix_chunks_metadata", table_name="chunks")
    op.drop_index("ix_chunks_doc", table_name="chunks")
    op.drop_index("ix_chunks_parent", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("ux_jobs_active", table_name="ingestion_jobs")
    op.drop_index("ix_jobs_status_created", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
    op.drop_index("ux_documents_space_checksum", table_name="documents")
    op.drop_index("ix_documents_space", table_name="documents")
    op.drop_table("documents")
    op.drop_table("stored_objects")
    op.drop_table("space_memberships")
    op.drop_index("ix_spaces_tenant", table_name="spaces")
    op.drop_table("spaces")
    op.drop_table("users")
    op.drop_table("tenants")
