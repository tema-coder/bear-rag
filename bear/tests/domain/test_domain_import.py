"""Лёгкость импорта ``bear.domain`` (AC-1, REQ-B1)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HEAVY_MODULES = ("sqlalchemy", "qdrant_client", "torch", "redis", "httpx")


def test_import_domain_does_not_load_heavy_dependencies() -> None:
    code = (
        "import sys\n"
        "import bear.domain\n"
        "heavy = [name for name in "
        f"{HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(';'.join(heavy))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", (
        "bear.domain imported heavy modules: " + result.stdout.strip()
    )


def test_import_domain_exposes_public_contract() -> None:
    from bear import domain

    expected = {
        "Tenant",
        "User",
        "Space",
        "SpaceMembership",
        "Document",
        "StoredObject",
        "IngestionJob",
        "Chunk",
        "SpaceRetrievalConfig",
        "ParsedDocument",
        "ContentBlock",
        "VectorPoint",
        "SparseVector",
        "ModelDescriptor",
        "CollectionSpec",
        "DocumentStatus",
        "IngestionJobStatus",
        "Role",
        "ContentBlockType",
        "ParentKind",
        "RetrievalScope",
        "BranchHit",
        "FusedHit",
        "RerankHit",
        "MatchedChild",
        "ParentResult",
        "SearchTrace",
        "SearchResponse",
        "UploadRequest",
        "UploadResult",
        "ProcessRequest",
        "ProcessResult",
        "IndexStats",
        "BearError",
        "ConfigurationError",
        "NotFoundError",
        "PermissionDeniedError",
        "ValidationError",
        "ConflictError",
        "ModelUnavailableError",
        "VectorStoreUnavailableError",
        "ObjectStorageUnavailableError",
        "DiagnosticsForbiddenError",
        "EmbeddingProvider",
        "SparseEncoder",
        "Reranker",
        "VectorIndex",
        "ObjectStorage",
        "AuthorizationProvider",
        "AuthenticationProvider",
        "CacheStore",
        "StreamsPublisher",
        "DocumentParser",
        "ChunkingStrategy",
        "fuse_rrf",
        "sanitize_score",
        "dedupe_parents",
        "config_hash",
    }
    assert expected.issubset(set(domain.__all__))
