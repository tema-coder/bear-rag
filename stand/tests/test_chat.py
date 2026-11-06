"""Pure-тесты чата стенда: параметры, скоуп, payload и экспорт (REQ-S7…S13)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from bear.domain.dto import (
    BranchHit,
    FusedHit,
    MatchedChild,
    ParentResult,
    RerankHit,
    SearchResponse,
    SearchTrace,
)
from bear.domain.enums import ParentKind
from bear.domain.errors import ValidationError
from stand.chat import (
    SearchParams,
    next_search_sequence,
    perform_search,
    record_search,
    search_payload,
    search_scope,
)
from stand.state import StandDocument, create_state, with_document


def _state(config, manifest, *, document: bool = True):
    state = create_state(config, manifest)
    if not document:
        return state
    return with_document(
        state,
        StandDocument(
            document_id=uuid4(),
            filename="doc.pdf",
            markdown="# Раздел",
            version=2,
        ),
    )


def _response(*, limits=None) -> SearchResponse:
    document_id = uuid4()
    dense = (
        BranchHit(
            chunk_id="c1",
            rank=1,
            score=0.9,
            payload={"text": "alpha first", "text_for_embedding": "alpha first"},
        ),
        BranchHit(
            chunk_id="c2",
            rank=2,
            score=0.5,
            payload={"text": "alpha second", "text_for_embedding": "alpha second"},
        ),
    )
    sparse = (
        BranchHit(
            chunk_id="c2",
            rank=1,
            score=0.7,
            payload={"text": "alpha second", "text_for_embedding": "alpha second"},
        ),
    )
    fused = (
        FusedHit(
            chunk_id="c2",
            rrf_score=1 / 62 + 1 / 61,
            dense_score=0.5,
            sparse_score=0.7,
            dense_rank=2,
            sparse_rank=1,
            parent_id="h_1",
            parent_kind=ParentKind.SECTION,
            text_preview="alpha second",
            document_id=document_id,
            document_version=2,
            chunk_order=2,
            text="alpha second",
        ),
        FusedHit(
            chunk_id="c1",
            rrf_score=1 / 61,
            dense_score=0.9,
            dense_rank=1,
            parent_id="h_1",
            parent_kind=ParentKind.SECTION,
            text_preview="alpha first",
            document_id=document_id,
            document_version=2,
            chunk_order=1,
            text="alpha first",
        ),
    )
    candidates = (
        RerankHit(
            chunk_id="c2",
            fused_rank=1,
            rerank_rank=1,
            rrf_score=fused[0].rrf_score,
            rerank_score=0.95,
            dense_score=0.5,
            sparse_score=0.7,
            parent_id="h_1",
            parent_kind=ParentKind.SECTION,
            delta=0,
            document_id=document_id,
            document_version=2,
        ),
        RerankHit(
            chunk_id="c1",
            fused_rank=2,
            rerank_rank=2,
            rrf_score=fused[1].rrf_score,
            rerank_score=0.85,
            dense_score=0.9,
            parent_id="h_1",
            parent_kind=ParentKind.SECTION,
            delta=0,
            document_id=document_id,
            document_version=2,
        ),
    )
    parents = (
        ParentResult(
            parent_id="h_1",
            parent_kind=ParentKind.SECTION,
            score=0.95,
            rrf_score=fused[0].rrf_score,
            breadcrumb="A > B",
            text="alpha first\n\nalpha second",
            truncated=False,
            matched_children=(
                MatchedChild(chunk_id="c2", rerank_score=0.95, rrf_score=fused[0].rrf_score),
                MatchedChild(chunk_id="c1", rerank_score=0.85, rrf_score=fused[1].rrf_score),
            ),
            document_id=document_id,
            document_version=2,
            chunk_id="c2",
        ),
    )
    trace = SearchTrace(
        limits=limits or {"top_k": 10, "prefetch": 50, "rerank_candidates": 20, "rrf_k": 60},
        timings={
            "embedding_ms": 1.0,
            "sparse_ms": 1.0,
            "dense_search_ms": 2.0,
            "sparse_search_ms": 2.0,
            "fusion_ms": 1.0,
            "rerank_ms": 3.0,
            "parent_ms": 1.0,
            "total_ms": 11.0,
        },
        dense_branch=dense,
        sparse_branch=sparse,
        fused=fused,
        rerank_candidates=candidates,
        final_children=candidates,
        final_parents=parents,
    )
    return SearchResponse(
        query="alpha",
        results=parents,
        diagnostics=trace,
        timings=dict(trace.timings),
        limits=dict(trace.limits),
    )


def test_params_strip_and_validate():
    params = SearchParams(query="  alpha  ")
    assert params.query == "alpha"
    assert (params.top_k, params.prefetch, params.rerank_candidates) == (10, 50, 20)
    assert params.use_rerank is True
    assert params.document_only is True
    with pytest.raises(ValidationError):
        SearchParams(query="   ")
    with pytest.raises(ValidationError):
        SearchParams(query="q", top_k=0)
    with pytest.raises(ValidationError):
        SearchParams(query="q", prefetch=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SearchParams(query="q", rerank_candidates=0)
    with pytest.raises(ValidationError):
        SearchParams(query="q", use_rerank="yes")  # type: ignore[arg-type]


def test_scope_filters_current_document_by_default(config, manifest):
    state = _state(config, manifest)
    assert state.document is not None
    filtered = search_scope(state, SearchParams(query="q"))
    assert filtered.tenant_id == "stand"
    assert filtered.space_id == state.run_id
    assert filtered.document_id == state.document.document_id
    assert filtered.document_version == 2

    whole_run = search_scope(state, SearchParams(query="q", document_only=False))
    assert whole_run.document_id is None
    assert whole_run.document_version is None

    no_document = search_scope(
        _state(config, manifest, document=False), SearchParams(query="q")
    )
    assert no_document.document_id is None


def test_perform_search_delegates_to_search_service(config, manifest):
    state = _state(config, manifest)
    calls: list[dict] = []
    response = _response()

    class Spy:
        async def search(self, user, query, scope, **kwargs):
            calls.append(
                {"user": user, "query": query, "scope": scope, **kwargs}
            )
            return response

    services = SimpleNamespace(search_service=Spy(), user=object())
    params = SearchParams(
        query="alpha",
        top_k=3,
        prefetch=7,
        rerank_candidates=4,
        use_rerank=False,
    )
    result = asyncio.run(perform_search(services, params, state))

    assert result is response
    assert len(calls) == 1
    call = calls[0]
    assert call["query"] == "alpha"
    assert call["scope"].document_id == state.document.document_id
    assert call["top_k"] == 3
    assert call["prefetch"] == 7
    assert call["rerank_candidates"] == 4
    assert call["use_rerank"] is False
    assert call["include_diagnostics"] is True


def test_search_payload_contains_all_five_slices(config, manifest):
    state = _state(config, manifest)
    response = _response()
    payload = search_payload(response, SearchParams(query="alpha"), state=state, sequence=1)

    assert set(payload) >= {
        "run_id",
        "query",
        "params",
        "document",
        "limits",
        "timings",
        "branches",
        "fused",
        "rerank_candidates",
        "final_children",
        "results",
    }
    assert payload["query"] == "alpha"
    assert payload["document"]["document_id"] == str(state.document.document_id)
    assert [hit["chunk_id"] for hit in payload["branches"]["dense"]] == ["c1", "c2"]
    assert [hit["chunk_id"] for hit in payload["branches"]["sparse"]] == ["c2"]
    assert [hit["rank"] for hit in payload["fused"]] == [1, 2]
    assert payload["fused"][1]["dense_rank"] == 1
    assert payload["fused"][1]["sparse_rank"] is None
    assert len(payload["rerank_candidates"]) == 2
    assert payload["rerank_candidates"][0]["rerank_score"] == 0.95
    assert payload["final_children"] == payload["rerank_candidates"]
    assert len(payload["results"]) == 1
    assert payload["results"][0]["matched_children"][0]["chunk_id"] == "c2"
    assert payload["results"][0]["parent_kind"] == "section"
    assert payload["results"][0]["truncated"] is False
    assert payload["timings"]["total_ms"] >= max(
        value for key, value in payload["timings"].items() if key != "total_ms"
    )
    # REQ-R4: экспорт сериализуется без NaN/Infinity.
    json.dumps(payload, allow_nan=False)


def test_payload_is_a_new_dict_and_does_not_mutate_response(config, manifest):
    state = _state(config, manifest)
    response = _response()
    payload = search_payload(response, SearchParams(query="alpha"), state=state, sequence=1)
    payload["fused"].clear()
    payload["limits"]["top_k"] = 999
    assert response.diagnostics is not None
    assert len(response.diagnostics.fused) == 2
    assert response.limits["top_k"] == 10


def test_record_search_writes_numbered_export_and_history(config, manifest, tmp_path):
    state = _state(config, manifest)
    original_history = state.history
    response = _response()

    first = record_search(
        state,
        response,
        SearchParams(query="alpha", top_k=10),
        runs_dir=tmp_path,
    )
    assert first.sequence == 1
    assert first.path == tmp_path / state.run_id / "searches" / "1.json"
    data = json.loads(first.path.read_text(encoding="utf-8"))
    assert data["sequence"] == 1
    assert data["query"] == "alpha"
    assert data["results"][0]["matched_children"]

    assert state.history == original_history
    assert len(first.state.history) == len(original_history) + 1
    record = first.state.history[-1]
    assert record.query == "alpha"
    assert record.result_count == 1
    assert record.top_chunk_ids == ("c2", "c1")
    assert record.timings["total_ms"] == 11.0
    assert next_search_sequence(state.run_id, tmp_path) == 2

    second = record_search(
        first.state,
        response,
        SearchParams(query="alpha"),
        runs_dir=tmp_path,
    )
    assert second.sequence == 2
    assert (tmp_path / state.run_id / "searches" / "2.json").is_file()


def test_record_search_uses_clamped_limits_from_trace(config, manifest, tmp_path):
    state = _state(config, manifest)
    response = _response(
        limits={"top_k": 5, "prefetch": 8, "rerank_candidates": 3, "rrf_k": 60}
    )
    saved = record_search(
        state,
        response,
        SearchParams(query="alpha", top_k=50, prefetch=50, rerank_candidates=20),
        runs_dir=tmp_path,
    )
    record = saved.state.history[-1]
    assert (record.top_k, record.prefetch, record.rerank_candidates) == (5, 8, 3)


def test_payload_without_diagnostics_keeps_empty_slices(config, manifest):
    state = _state(config, manifest, document=False)
    response = replace(_response(), diagnostics=None)
    payload = search_payload(response, SearchParams(query="alpha"), state=state, sequence=1)
    assert payload["branches"] == {"dense": [], "sparse": []}
    assert payload["fused"] == []
    assert payload["rerank_candidates"] == []
    assert payload["final_children"] == []
    assert payload["results"][0]["parent_id"] == "h_1"


def test_payload_rejects_invalid_sequence(config, manifest):
    state = _state(config, manifest)
    with pytest.raises(ValidationError):
        search_payload(_response(), SearchParams(query="q"), state=state, sequence=0)


def test_document_in_state_remains_unchanged(config, manifest, tmp_path):
    state = _state(config, manifest)
    document = state.document
    record_search(state, _response(), SearchParams(query="alpha"), runs_dir=tmp_path)
    assert state.document is document
    assert isinstance(document.document_id, UUID)
