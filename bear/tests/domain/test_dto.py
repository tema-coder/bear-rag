"""DTO: валидация ACL-скоупа и нормализация последовательностей."""

from __future__ import annotations

from uuid import uuid4

import pytest

from bear.domain.dto import (
    BranchHit,
    MatchedChild,
    ParentResult,
    RetrievalScope,
    SearchResponse,
    SearchTrace,
)
from bear.domain.enums import ParentKind
from bear.domain.errors import ConfigurationError, ValidationError


@pytest.mark.parametrize("field", ["tenant_id", "space_id"])
@pytest.mark.parametrize("value", ["", "   ", None])
def test_retrieval_scope_requires_acl_ids(field: str, value: object) -> None:
    kwargs: dict[str, object] = {"tenant_id": "tenant", "space_id": "space"}
    kwargs[field] = value
    with pytest.raises(ConfigurationError):
        RetrievalScope(**kwargs)  # type: ignore[arg-type]


def test_retrieval_scope_copies_block_types() -> None:
    block_types = ["text", "table"]
    scope = RetrievalScope(
        tenant_id="tenant",
        space_id="space",
        block_types=block_types,  # type: ignore[arg-type]
    )
    block_types.append("image")
    assert scope.block_types == ("text", "table")


def test_retrieval_scope_rejects_unknown_block_type() -> None:
    with pytest.raises(ValidationError):
        RetrievalScope(
            tenant_id="tenant",
            space_id="space",
            block_types=("video",),
        )


def test_branch_hit_copies_payload() -> None:
    payload = {"parent_id": "h_1"}
    hit = BranchHit(chunk_id="c1", rank=1, score=0.5, payload=payload)
    payload["parent_id"] = "h_2"
    assert hit.payload == {"parent_id": "h_1"}


def test_search_trace_normalizes_lists_to_tuples() -> None:
    hit = BranchHit(chunk_id="c1", rank=1, score=0.5)
    trace = SearchTrace(dense_branch=[hit], sparse_branch=[])  # type: ignore[arg-type]
    assert trace.dense_branch == (hit,)
    assert trace.sparse_branch == ()


def test_parent_result_normalizes_matched_children() -> None:
    child = MatchedChild(chunk_id="c1", rerank_score=0.9, rrf_score=0.03)
    children = [child]
    result = ParentResult(
        parent_id="h_1",
        parent_kind=ParentKind.SECTION,
        score=0.9,
        rrf_score=0.03,
        matched_children=children,  # type: ignore[arg-type]
    )
    children.append(child)
    assert result.matched_children == (child,)


def test_search_response_has_no_diagnostics_by_default() -> None:
    response = SearchResponse(query="q")
    assert response.diagnostics is None
    assert response.results == ()


def test_search_response_copies_limits_and_timings() -> None:
    timings = {"total_ms": 1.0}
    limits = {"top_k": 10}
    response = SearchResponse(query="q", timings=timings, limits=limits)
    timings["total_ms"] = 2.0
    limits["top_k"] = 20
    assert response.timings == {"total_ms": 1.0}
    assert response.limits == {"top_k": 10}


def test_parent_result_keeps_document_identity_for_dedupe() -> None:
    document_id = uuid4()
    result = ParentResult(
        parent_id="h_1",
        parent_kind=ParentKind.SECTION,
        score=1.0,
        rrf_score=0.1,
        document_id=document_id,
        document_version=2,
    )
    assert result.document_id == document_id
    assert result.document_version == 2
