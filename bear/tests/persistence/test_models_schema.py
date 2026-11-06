"""Unit: declarative-модели соответствуют Приложению D.1 (без подключения к PG)."""

from __future__ import annotations

from bear.infrastructure.persistence.postgresql.models import Base

EXPECTED_TABLES = {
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

EXPECTED_INDEXES = {
    "spaces": {"ix_spaces_tenant"},
    "documents": {"ix_documents_space", "ux_documents_space_checksum"},
    "ingestion_jobs": {"ix_jobs_status_created", "ux_jobs_active"},
    "chunks": {"ix_chunks_parent", "ix_chunks_doc", "ix_chunks_metadata"},
}


def test_all_d1_tables_present() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


def test_indexes_present() -> None:
    for table_name, expected in EXPECTED_INDEXES.items():
        names = {index.name for index in Base.metadata.tables[table_name].indexes}
        assert expected <= names, (table_name, names)


def test_partial_unique_indexes() -> None:
    documents = Base.metadata.tables["documents"]
    checksum_index = next(
        index for index in documents.indexes if index.name == "ux_documents_space_checksum"
    )
    assert checksum_index.unique is True
    assert "deleted_at IS NULL" in str(
        checksum_index.dialect_options["postgresql"]["where"]
    )

    jobs = Base.metadata.tables["ingestion_jobs"]
    active_index = next(
        index for index in jobs.indexes if index.name == "ux_jobs_active"
    )
    assert active_index.unique is True
    assert "QUEUED" in str(active_index.dialect_options["postgresql"]["where"])
    assert "PROCESSING" in str(active_index.dialect_options["postgresql"]["where"])


def test_chunk_parent_columns_and_gin_index() -> None:
    chunks = Base.metadata.tables["chunks"]
    assert {
        "parent_id",
        "parent_kind",
        "chunk_order",
        "breadcrumb",
        "text_for_embedding",
        "block_type",
    } <= set(chunks.columns.keys())

    gin = next(index for index in chunks.indexes if index.name == "ix_chunks_metadata")
    assert gin.dialect_options["postgresql"]["using"] == "gin"


def test_document_soft_delete_and_job_cascade() -> None:
    documents = Base.metadata.tables["documents"]
    assert "deleted_at" in documents.columns

    chunks = Base.metadata.tables["chunks"]
    document_fk = next(
        fk for fk in chunks.foreign_keys if fk.parent.name == "document_id"
    )
    assert document_fk.ondelete == "CASCADE"

    jobs = Base.metadata.tables["ingestion_jobs"]
    job_fk = next(
        fk for fk in jobs.foreign_keys if fk.parent.name == "document_id"
    )
    assert job_fk.ondelete == "CASCADE"
