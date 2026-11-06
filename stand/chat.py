"""Retrieval-only чат стенда: параметры, вызов SearchService и экспорт (REQ-S7…S13).

Модуль не импортирует Streamlit и не дублирует поисковую логику: единственная
точка входа — ``bear.application.search.SearchService.search`` (через
``StandServices.search_service``). Здесь живут только:

* валидация формы (``SearchParams``);
* построение ACL-скоупа с фильтром по документу;
* сериализация всех пяти диагностических срезов в ``searches/<n>.json``;
* запись истории поиска в ``StandState`` без мутации входного состояния.

Текст документов и query не логируются; экспорт — явное действие пользователя.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

from bear.domain.dto import (
    BranchHit,
    FusedHit,
    ParentResult,
    RerankHit,
    RetrievalScope,
    SearchResponse,
)
from bear.domain.errors import ValidationError
from bear.domain.retrieval import sanitize_score
from stand import runs
from stand.state import SearchRecord, StandState, append_history

__all__ = [
    "DEFAULT_PREFETCH",
    "DEFAULT_RERANK_CANDIDATES",
    "DEFAULT_TOP_K",
    "SearchExport",
    "SearchParams",
    "next_search_sequence",
    "perform_search",
    "record_search",
    "search_payload",
    "search_scope",
]

DEFAULT_TOP_K = 10
DEFAULT_PREFETCH = 50
DEFAULT_RERANK_CANDIDATES = 20


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _enum_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    return value


@dataclass(frozen=True, slots=True)
class SearchParams:
    """Параметры одного поиска из формы Chat (REQ-S7)."""

    query: str
    top_k: int = DEFAULT_TOP_K
    prefetch: int = DEFAULT_PREFETCH
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    use_rerank: bool = True
    document_only: bool = True

    def __post_init__(self) -> None:
        query = str(self.query).strip()
        if not query:
            raise ValidationError("Введите запрос: пустой запрос не ищется.")
        object.__setattr__(self, "query", query)
        for name, minimum in (
            ("top_k", 1),
            ("prefetch", 1),
            ("rerank_candidates", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValidationError(f"{name} должен быть целым числом.")
            if value < minimum:
                raise ValidationError(f"{name} должен быть >= {minimum}.")
        for name in ("use_rerank", "document_only"):
            if not isinstance(getattr(self, name), bool):
                raise ValidationError(f"{name} должен быть boolean.")

    def to_dict(self) -> dict[str, Any]:
        """Новый JSON-совместимый словарь параметров."""

        return {
            "query": self.query,
            "top_k": self.top_k,
            "prefetch": self.prefetch,
            "rerank_candidates": self.rerank_candidates,
            "use_rerank": self.use_rerank,
            "document_only": self.document_only,
        }


def search_scope(state: StandState, params: SearchParams) -> RetrievalScope:
    """ACL-скоуп поиска; фильтр по документу включён для текущего run (REQ-S7)."""

    document_id: UUID | None = None
    document_version: int | None = None
    if params.document_only and state.document is not None:
        document_id = state.document.document_id
        document_version = int(state.document.version)
    return RetrievalScope(
        tenant_id=state.tenant_id,
        space_id=state.run_id,
        document_id=document_id,
        document_version=document_version,
    )


async def perform_search(services: Any, params: SearchParams, state: StandState) -> SearchResponse:
    """Вызывает ``SearchService.search`` с диагностикой; своей логики поиска нет."""

    return await services.search_service.search(
        services.user,
        params.query,
        search_scope(state, params),
        top_k=params.top_k,
        prefetch=params.prefetch,
        rerank_candidates=params.rerank_candidates,
        use_rerank=params.use_rerank,
        include_diagnostics=True,
    )


def next_search_sequence(run_id: str, runs_dir: str | Path | None = None) -> int:
    """Следующий номер ``searches/<n>.json`` (нумерация не сбрасывается историей)."""

    numbers = runs.list_searches(run_id, runs_dir)
    return (max(numbers) + 1) if numbers else 1


def _branch_record(hit: BranchHit) -> dict[str, Any]:
    return {
        "rank": int(hit.rank),
        "chunk_id": str(hit.chunk_id),
        "score": sanitize_score(hit.score),
    }


def _fused_record(rank: int, hit: FusedHit) -> dict[str, Any]:
    return {
        "rank": int(rank),
        "chunk_id": str(hit.chunk_id),
        "rrf_score": sanitize_score(hit.rrf_score),
        "dense_rank": hit.dense_rank,
        "dense_score": sanitize_score(hit.dense_score),
        "sparse_rank": hit.sparse_rank,
        "sparse_score": sanitize_score(hit.sparse_score),
    }


def _rerank_record(hit: RerankHit) -> dict[str, Any]:
    return {
        "fused_rank": int(hit.fused_rank),
        "rerank_rank": int(hit.rerank_rank),
        "chunk_id": str(hit.chunk_id),
        "rrf_score": sanitize_score(hit.rrf_score),
        "rerank_score": sanitize_score(hit.rerank_score),
        "delta": int(hit.delta),
        "dense_score": sanitize_score(hit.dense_score),
        "sparse_score": sanitize_score(hit.sparse_score),
        "parent_id": hit.parent_id,
        "parent_kind": _enum_value(hit.parent_kind),
        "text_preview": str(hit.text_preview or ""),
    }


def _parent_record(result: ParentResult) -> dict[str, Any]:
    return {
        "score": sanitize_score(result.score),
        "rrf_score": sanitize_score(result.rrf_score),
        "parent_id": result.parent_id,
        "parent_kind": _enum_value(result.parent_kind),
        "breadcrumb": result.breadcrumb,
        "text": str(result.text or ""),
        "truncated": bool(result.truncated),
        "parent_missing": bool(result.parent_missing),
        "matched_children": [
            {
                "chunk_id": str(child.chunk_id),
                "rerank_score": sanitize_score(child.rerank_score),
                "rrf_score": sanitize_score(child.rrf_score),
            }
            for child in result.matched_children
        ],
        "document_id": None
        if result.document_id is None
        else str(result.document_id),
        "document_version": result.document_version,
        "chunk_id": result.chunk_id,
    }


def _diagnostics(response: SearchResponse) -> Any:
    return response.diagnostics


def search_payload(
    response: SearchResponse,
    params: SearchParams,
    *,
    state: StandState,
    sequence: int,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Полный ``searches/<n>.json``: все пять срезов, лимиты и тайминги.

    Возвращает новый словарь; ``response``/``state`` не изменяются.
    """

    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValidationError("sequence поиска должен быть положительным целым.")
    trace = _diagnostics(response)
    dense_branch: Sequence[BranchHit] = () if trace is None else trace.dense_branch
    sparse_branch: Sequence[BranchHit] = () if trace is None else trace.sparse_branch
    fused: Sequence[FusedHit] = () if trace is None else trace.fused
    candidates: Sequence[RerankHit] = (
        () if trace is None else trace.rerank_candidates
    )
    final_children: Sequence[RerankHit] = () if trace is None else trace.final_children

    return {
        "run_id": state.run_id,
        "tenant_id": state.tenant_id,
        "sequence": int(sequence),
        "created_at": created_at or _utcnow(),
        "query": response.query,
        "params": params.to_dict(),
        "document": (
            None
            if state.document is None
            else {
                "document_id": str(state.document.document_id),
                "filename": state.document.filename,
                "version": int(state.document.version),
            }
        ),
        "limits": dict(response.limits),
        "timings": dict(response.timings),
        "branches": {
            "dense": [_branch_record(hit) for hit in dense_branch],
            "sparse": [_branch_record(hit) for hit in sparse_branch],
        },
        "fused": [
            _fused_record(rank, hit) for rank, hit in enumerate(fused, start=1)
        ],
        "rerank_candidates": [_rerank_record(hit) for hit in candidates],
        "final_children": [_rerank_record(hit) for hit in final_children],
        "results": [_parent_record(result) for result in response.results],
    }


@dataclass(frozen=True, slots=True)
class SearchExport:
    """Результат сохранения поиска: новое состояние, файл, номер и payload."""

    state: StandState
    path: Path
    sequence: int
    payload: Mapping[str, Any] = field(default_factory=dict)


def _actual_limits(response: SearchResponse, params: SearchParams) -> tuple[int, int, int]:
    limits = response.limits or {}

    def value(name: str, fallback: int) -> int:
        raw = limits.get(name)
        return raw if isinstance(raw, int) and not isinstance(raw, bool) else fallback

    return (
        value("top_k", params.top_k),
        value("prefetch", params.prefetch),
        value("rerank_candidates", params.rerank_candidates),
    )


def record_search(
    state: StandState,
    response: SearchResponse,
    params: SearchParams,
    *,
    sequence: int | None = None,
    runs_dir: str | Path | None = None,
) -> SearchExport:
    """Пишет ``searches/<n>.json`` и добавляет запись в историю (без мутации)."""

    number = sequence if sequence is not None else next_search_sequence(
        state.run_id, runs_dir
    )
    payload = search_payload(
        response,
        params,
        state=state,
        sequence=number,
    )
    path = runs.write_search(state.run_id, number, payload, runs_dir)
    trace = response.diagnostics
    top_ids = (
        tuple(hit.chunk_id for hit in trace.final_children[:10])
        if trace is not None
        else ()
    )
    top_k, prefetch, candidates = _actual_limits(response, params)
    record = SearchRecord(
        query=response.query,
        top_k=top_k,
        prefetch=prefetch,
        rerank_candidates=candidates,
        use_rerank=params.use_rerank,
        result_count=len(response.results),
        timings=dict(response.timings),
        top_chunk_ids=top_ids,
    )
    new_state = append_history(state, record)
    return SearchExport(
        state=new_state,
        path=path,
        sequence=number,
        payload=payload,
    )
