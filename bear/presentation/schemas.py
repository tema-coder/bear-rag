"""Pydantic v2-схемы API BEAR (REQ-B13, Приложение G).

Схемы описывают только транспортный контракт. Доменные объекты не
мутируются: преобразование идёт через ``from_attributes``/``model_validate``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from bear.domain.enums import (
    ContentBlockType,
    DocumentStatus,
    ModelRole,
    ParentKind,
)

__all__ = [
    "BranchHitResponse",
    "DocumentListResponse",
    "DocumentResponse",
    "ErrorDetail",
    "ErrorResponse",
    "FusedHitResponse",
    "HealthResponse",
    "MatchedChildResponse",
    "ModelDescriptorResponse",
    "ParentResultResponse",
    "ReadinessResponse",
    "RerankHitResponse",
    "SearchDiagnosticsResponse",
    "SearchRequest",
    "SearchResponseSchema",
    "UploadResponse",
]


class _FromDomain(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------------------
# Ошибки и служебные ответы
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    """Внутренний объект единого конверта ошибок."""

    code: str
    message: str
    trace_id: str


class ErrorResponse(BaseModel):
    """Единый конверт ошибок: ``{"error": {...}}`` (Приложение G)."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str = "ok"


class ReadinessResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    checks: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Документы
# ---------------------------------------------------------------------------


class UploadResponse(_FromDomain):
    document_id: UUID
    job_id: UUID
    status: DocumentStatus


class DocumentResponse(_FromDomain):
    id: UUID
    tenant_id: UUID
    space_id: UUID
    owner_id: UUID | None = None
    original_object_id: UUID | None = None
    filename: str
    mime_type: str | None = None
    size: int = 0
    checksum: str | None = None
    status: DocumentStatus
    version: int = 1
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Поиск
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="Поисковый запрос")
    top_k: int | None = Field(default=None, ge=1, le=1000)
    prefetch: int | None = Field(default=None, ge=1, le=10_000)
    rerank_candidates: int | None = Field(default=None, ge=1, le=10_000)
    use_rerank: bool = True
    include_diagnostics: bool = False
    block_types: list[ContentBlockType] = Field(default_factory=list)


class MatchedChildResponse(_FromDomain):
    chunk_id: str
    rerank_score: float | None = None
    rrf_score: float = 0.0


class ParentResultResponse(_FromDomain):
    parent_id: str | None = None
    parent_kind: ParentKind
    score: float
    rrf_score: float
    breadcrumb: str | None = None
    text: str = ""
    truncated: bool = False
    parent_missing: bool = False
    matched_children: list[MatchedChildResponse] = Field(default_factory=list)
    document_id: UUID | None = None
    document_version: int | None = None
    chunk_id: str | None = None


class BranchHitResponse(_FromDomain):
    chunk_id: str
    rank: int
    score: float
    payload: dict[str, Any] = Field(default_factory=dict)


class FusedHitResponse(_FromDomain):
    chunk_id: str
    rrf_score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    parent_id: str | None = None
    parent_kind: ParentKind = ParentKind.NONE
    text_preview: str = ""
    document_id: UUID | None = None
    document_version: int | None = None
    chunk_order: int = 0
    text: str = ""


class RerankHitResponse(_FromDomain):
    chunk_id: str
    fused_rank: int
    rerank_rank: int
    rrf_score: float
    rerank_score: float | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    parent_id: str | None = None
    parent_kind: ParentKind = ParentKind.NONE
    text_preview: str = ""
    delta: int = 0
    document_id: UUID | None = None
    document_version: int | None = None
    chunk_order: int = 0
    text: str = ""


class SearchDiagnosticsResponse(_FromDomain):
    limits: dict[str, int] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
    dense_branch: list[BranchHitResponse] = Field(default_factory=list)
    sparse_branch: list[BranchHitResponse] = Field(default_factory=list)
    fused: list[FusedHitResponse] = Field(default_factory=list)
    rerank_candidates: list[RerankHitResponse] = Field(default_factory=list)
    final_children: list[RerankHitResponse] = Field(default_factory=list)
    final_parents: list[ParentResultResponse] = Field(default_factory=list)


class SearchResponseSchema(BaseModel):
    query: str
    results: list[ParentResultResponse] = Field(default_factory=list)
    diagnostics: SearchDiagnosticsResponse | None = None
    timings: dict[str, float] = Field(default_factory=dict)
    limits: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Модели
# ---------------------------------------------------------------------------


class ModelDescriptorResponse(_FromDomain):
    id: str
    role: ModelRole
    provider: str
    source: str
    model_name: str | None = None
    path: str | None = None
    revision: str | None = None
    dimension: int | None = None
    pooling: str | None = None
    normalize: bool = True
    dtype: str = "float32"
    max_tokens: int | None = None
    license: str = ""
    sha256: str = ""
    available: bool = False
    loaded: bool = False
    query_instruction: str | None = None
    trust_remote_code: bool = False
