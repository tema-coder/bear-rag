"""DTO домена и application-слоя BEAR.

Только frozen dataclass-ы и примитивы. Модуль не зависит от Pydantic,
httpx, Qdrant или ORM: это позволяет собирать ответы и trace в unit-тестах
без инфраструктуры (TECH-2).

Кортежи в DTO нормализуются в ``__post_init__``: список, переданный
вызывающим кодом, не может потом изменить DTO.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from bear.domain.enums import ContentBlockType, DocumentStatus, ParentKind
from bear.domain.errors import ConfigurationError, ValidationError

__all__ = [
    "BranchHit",
    "FusedHit",
    "IndexStats",
    "MatchedChild",
    "ParentResult",
    "ProcessRequest",
    "ProcessResult",
    "RerankHit",
    "RetrievalScope",
    "SearchResponse",
    "SearchTrace",
    "UploadRequest",
    "UploadResult",
]


@dataclass(frozen=True, slots=True)
class RetrievalScope:
    """Обязательный ACL-скоуп поиска/удаления (REQ-R10).

    ``tenant_id`` и ``space_id`` не могут быть пустыми: хранилище не имеет
    права «тихо» искать по всем данным. ``block_types`` — опциональный
    фильтр ``text``/``table``/``image`` (REQ-R13).
    """

    tenant_id: str
    space_id: str
    document_id: UUID | None = None
    document_version: int | None = None
    block_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("tenant_id", "space_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(
                    f"RetrievalScope.{name} is required and must be a non-empty string"
                )
        block_types = tuple(str(item) for item in self.block_types)
        allowed = {item.value for item in ContentBlockType}
        invalid = sorted(set(block_types) - allowed)
        if invalid:
            raise ValidationError(
                "RetrievalScope.block_types contains unknown values: "
                + ", ".join(invalid)
            )
        object.__setattr__(self, "block_types", block_types)


@dataclass(frozen=True, slots=True)
class BranchHit:
    """Хит одной ветки поиска (dense или sparse) с рангом и сырым скором."""

    chunk_id: str
    rank: int
    score: float
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", dict(self.payload))


@dataclass(frozen=True, slots=True)
class FusedHit:
    """Результат RRF-фузии: скоры/ранги обеих веток и parent-контекст."""

    chunk_id: str
    rrf_score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    parent_id: str | None = None
    parent_kind: ParentKind = ParentKind.NONE
    text_preview: str = ""
    # Дополнительный контекст для parent expansion (Приложение H).
    document_id: UUID | None = None
    document_version: int | None = None
    chunk_order: int = 0
    text: str = ""


@dataclass(frozen=True, slots=True)
class RerankHit:
    """Кандидат реранка с позициями до и после реранка."""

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
    # Дополнительный контекст для parent expansion.
    document_id: UUID | None = None
    document_version: int | None = None
    chunk_order: int = 0
    text: str = ""


@dataclass(frozen=True, slots=True)
class MatchedChild:
    """Ребёнок, который схлопнулся в родителя (REQ-R7)."""

    chunk_id: str
    rerank_score: float | None = None
    rrf_score: float = 0.0


@dataclass(frozen=True, slots=True)
class ParentResult:
    """Уникальный родитель в итоговой выдаче.

    ``parent_id`` для ``section`` — id заголовка, для ``document``/``none`` —
    id самого чанка (``parent_id=doc_<id>`` не разворачивается, ADR-015).
    ``chunk_id`` хранится для ключа дедупликации leaf-результатов.
    """

    parent_id: str | None
    parent_kind: ParentKind
    score: float
    rrf_score: float
    breadcrumb: str | None = None
    text: str = ""
    truncated: bool = False
    parent_missing: bool = False
    matched_children: tuple[MatchedChild, ...] = ()
    document_id: UUID | None = None
    document_version: int | None = None
    chunk_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "matched_children", tuple(self.matched_children))


@dataclass(frozen=True, slots=True)
class SearchTrace:
    """Полная диагностика поиска (выдаётся только админу, ADR-016)."""

    limits: Mapping[str, int] = field(default_factory=dict)
    timings: Mapping[str, float] = field(default_factory=dict)
    dense_branch: tuple[BranchHit, ...] = ()
    sparse_branch: tuple[BranchHit, ...] = ()
    fused: tuple[FusedHit, ...] = ()
    rerank_candidates: tuple[RerankHit, ...] = ()
    final_children: tuple[RerankHit, ...] = ()
    final_parents: tuple[ParentResult, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "limits", dict(self.limits))
        object.__setattr__(self, "timings", dict(self.timings))
        object.__setattr__(self, "dense_branch", tuple(self.dense_branch))
        object.__setattr__(self, "sparse_branch", tuple(self.sparse_branch))
        object.__setattr__(self, "fused", tuple(self.fused))
        object.__setattr__(self, "rerank_candidates", tuple(self.rerank_candidates))
        object.__setattr__(self, "final_children", tuple(self.final_children))
        object.__setattr__(self, "final_parents", tuple(self.final_parents))


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Ответ поиска: уникальные родители и опциональный trace."""

    query: str
    results: tuple[ParentResult, ...] = ()
    diagnostics: SearchTrace | None = None
    timings: Mapping[str, float] = field(default_factory=dict)
    limits: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "results", tuple(self.results))
        object.__setattr__(self, "timings", dict(self.timings))
        object.__setattr__(self, "limits", dict(self.limits))


@dataclass(frozen=True, slots=True)
class UploadRequest:
    """Параметры загрузки документа (метаданные, без тела файла)."""

    space_id: UUID
    filename: str
    mime_type: str | None = None
    size: int = 0
    checksum: str | None = None


@dataclass(frozen=True, slots=True)
class UploadResult:
    """Результат upload: созданные документ и job."""

    document_id: UUID
    job_id: UUID
    status: DocumentStatus = DocumentStatus.UPLOADED


@dataclass(frozen=True, slots=True)
class ProcessRequest:
    """Запрос обработки документа worker-ом."""

    document_id: UUID
    document_version: int = 1
    job_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """Итог обработки документа."""

    document_id: UUID
    document_version: int = 1
    chunks_count: int = 0
    points_count: int = 0
    status: DocumentStatus = DocumentStatus.READY
    duration_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Сводка по коллекции (порт ``VectorIndex.stats``)."""

    collection: str
    points: int
    dimension: int
    sparse: bool = False
    distance: str = "Cosine"
    config_hash: str | None = None
