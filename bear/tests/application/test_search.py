"""Unit-тесты SearchService: RRF, реранк, parent-child, ACL и тайминги.

Тесты используют только fake-порты ``bear.domain.ports``: без Qdrant,
PostgreSQL, моделей и сети.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest

from bear.application.search import SearchService
from bear.domain.dto import BranchHit, RetrievalScope
from bear.domain.entities import Chunk, SpaceRetrievalConfig, SparseVector, User
from bear.domain.enums import ParentKind
from bear.domain.errors import (
    ConfigurationError,
    DiagnosticsForbiddenError,
    PermissionDeniedError,
    ValidationError,
)

DOC_ID = UUID("22222222-2222-2222-2222-222222222222")
SPACE_ID = UUID("11111111-1111-1111-1111-111111111111")
USER = User(external_subject="tester", email="tester@example.com")
SCOPE = RetrievalScope(tenant_id="tenant-1", space_id=str(SPACE_ID))


def _payload(
    text: str = "text",
    *,
    parent_id: str | None = "h_1",
    parent_kind: str = "section",
    document_version: int = 1,
    chunk_order: int = 0,
    breadcrumb: str | None = "Section",
    text_for_embedding: str | None = None,
) -> dict[str, Any]:
    return {
        "document_id": str(DOC_ID),
        "document_version": document_version,
        "parent_id": parent_id,
        "parent_kind": parent_kind,
        "chunk_order": chunk_order,
        "breadcrumb": breadcrumb,
        "text": text,
        "text_for_embedding": text_for_embedding,
    }


def _hit(chunk_id: str, rank: int, score: float = 1.0, **payload: Any) -> BranchHit:
    return BranchHit(chunk_id=chunk_id, rank=rank, score=score, payload=payload)


def _leaf(chunk_id: str, rank: int, text: str = "text", **payload: Any) -> BranchHit:
    data = _payload(
        text,
        parent_id=None,
        parent_kind="none",
        breadcrumb=None,
        **payload,
    )
    return _hit(chunk_id, rank, **data)


def _section(chunk_id: str, rank: int, text: str = "text", **payload: Any) -> BranchHit:
    return _hit(chunk_id, rank, **_payload(text, **payload))


def _chunk(text: str, order: int, *, parent_id: str = "h_1") -> Chunk:
    return Chunk(
        document_id=DOC_ID,
        sequence=order,
        text=text,
        parent_id=parent_id,
        parent_kind=ParentKind.SECTION,
        chunk_order=order,
    )


class FakeAuth:
    def __init__(self, *, can_search: bool = True, admin: bool = True) -> None:
        self.search = can_search
        self.admin = admin
        self.calls: list[tuple[str, UUID]] = []

    async def can_search(self, user: User, space_id: UUID) -> bool:
        self.calls.append(("search", space_id))
        return self.search

    async def can_admin_space(self, user: User, space_id: UUID) -> bool:
        return self.admin

    async def can_admin_system(self, user: User) -> bool:
        return self.admin


class FakeEmbedding:
    def __init__(self, vector: tuple[float, ...] = (1.0, 0.0)) -> None:
        self.vector = vector
        self.calls: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return list(self.vector)


class FakeSparse:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def encode_query(self, text: str) -> SparseVector:
        self.calls.append(text)
        return SparseVector(indices=(1,), values=(1.0,))


class FakeReranker:
    def __init__(
        self,
        scores: list[float] | None = None,
        *,
        raise_on_call: bool = False,
    ) -> None:
        self.scores = scores
        self.raise_on_call = raise_on_call
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(self, query: str, passages: Any) -> list[float]:
        self.calls.append((query, list(passages)))
        if self.raise_on_call:
            raise AssertionError("reranker must not be called")
        if self.scores is not None:
            return list(self.scores)
        return [0.5 for _ in passages]


class FakeIndex:
    def __init__(
        self,
        dense_hits: list[BranchHit] | None = None,
        sparse_hits: list[BranchHit] | None = None,
        *,
        delay: float = 0.0,
    ) -> None:
        self.dense_hits = list(dense_hits or [])
        self.sparse_hits = list(sparse_hits or [])
        self.delay = delay
        self.dense_calls: list[tuple[RetrievalScope, int]] = []
        self.sparse_calls: list[tuple[RetrievalScope, int]] = []
        self.scroll_calls: list[tuple[Any, int, str]] = []
        self.reads = 0

    async def search_dense(
        self, vector: Any, scope: RetrievalScope, top_k: int
    ) -> list[BranchHit]:
        self.reads += 1
        self.dense_calls.append((scope, top_k))
        if self.delay:
            await asyncio.sleep(self.delay)
        return list(self.dense_hits)

    async def search_sparse(
        self, vector: Any, scope: RetrievalScope, top_k: int
    ) -> list[BranchHit]:
        self.reads += 1
        self.sparse_calls.append((scope, top_k))
        if self.delay:
            await asyncio.sleep(self.delay)
        return list(self.sparse_hits)

    async def scroll_by_parent(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        self.scroll_calls.append((document_id, version, parent_id))
        return []


class FakeChunks:
    def __init__(self, by_parent: dict[str, list[Chunk]] | None = None) -> None:
        self.by_parent = by_parent or {}
        self.calls: list[tuple[UUID, int, str]] = []

    async def list_by_parent(
        self, document_id: UUID, version: int, parent_id: str
    ) -> list[Chunk]:
        self.calls.append((document_id, version, parent_id))
        return list(self.by_parent.get(parent_id, []))


class FakeConfigRepo:
    def __init__(self, config: SpaceRetrievalConfig | None) -> None:
        self.config = config
        self.calls = 0

    async def get(self, space_id: UUID) -> SpaceRetrievalConfig | None:
        self.calls += 1
        return self.config


class FakeResolver:
    def __init__(
        self,
        *,
        embedding: FakeEmbedding | None = None,
        sparse: FakeSparse | None = None,
        reranker: FakeReranker | None = None,
    ) -> None:
        self.embedding = embedding or FakeEmbedding()
        self.sparse = sparse or FakeSparse()
        self.reranker = reranker or FakeReranker()
        self.calls: list[tuple[str, str]] = []

    def resolve_dense(self, model_id: str) -> FakeEmbedding:
        self.calls.append(("dense", model_id))
        return self.embedding

    def resolve_sparse(self, model_id: str) -> FakeSparse:
        self.calls.append(("sparse", model_id))
        return self.sparse

    def resolve_reranker(self, model_id: str) -> FakeReranker:
        self.calls.append(("reranker", model_id))
        return self.reranker


def _settings(**overrides: int) -> SimpleNamespace:
    values = {"top_k": 10, "prefetch": 50, "rerank_candidates": 20, "rrf_k": 60}
    values.update(overrides)
    return SimpleNamespace(**values)


def _service(
    index: FakeIndex,
    *,
    auth: FakeAuth | None = None,
    reranker: FakeReranker | None = None,
    chunks: FakeChunks | None = None,
    embedding: FakeEmbedding | None = None,
    sparse: FakeSparse | None = None,
    config_repo: FakeConfigRepo | None = None,
    resolver: FakeResolver | None = None,
    settings: SimpleNamespace | None = None,
) -> SearchService:
    return SearchService(
        embedding=embedding or FakeEmbedding(),
        sparse=sparse or FakeSparse(),
        reranker=reranker if reranker is not None else FakeReranker(),
        index=index,
        chunks=chunks,
        auth=auth or FakeAuth(),
        config_repo=config_repo,
        resolver=resolver,
        settings=settings or _settings(),
    )


# ---------------------------------------------------------------------------
# RRF и порядок реранка
# ---------------------------------------------------------------------------


def test_rrf_matches_manual_formula() -> None:
    dense = [_leaf("a", 1), _leaf("b", 2)]
    sparse = [_leaf("b", 1), _leaf("c", 2)]
    index = FakeIndex(dense, sparse)

    response = asyncio.run(
        _service(index, reranker=FakeReranker()).search(
            USER,
            "query",
            SCOPE,
            use_rerank=False,
            include_diagnostics=True,
        )
    )

    assert response.diagnostics is not None
    fused = {hit.chunk_id: hit.rrf_score for hit in response.diagnostics.fused}
    assert fused["a"] == pytest.approx(1.0 / 61.0, abs=1e-9)
    assert fused["b"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0, abs=1e-9)
    assert fused["c"] == pytest.approx(1.0 / 62.0, abs=1e-9)
    assert [hit.chunk_id for hit in response.diagnostics.fused] == ["b", "a", "c"]
    assert [item.chunk_id for item in response.results] == ["b", "a", "c"]


def test_rerank_reorders_children_and_uses_text_for_embedding() -> None:
    dense = [
        _hit("c1", 1, text="T1", text_for_embedding="E1"),
        _hit("c2", 2, text="T2"),
        _hit("c3", 3, text="T3"),
    ]
    reranker = FakeReranker([0.1, 0.9, 0.5])
    response = asyncio.run(
        _service(FakeIndex(dense, []), reranker=reranker).search(
            USER,
            "query",
            SCOPE,
            top_k=2,
            include_diagnostics=True,
        )
    )

    assert reranker.calls[0][1] == ["E1", "T2", "T3"]
    assert [hit.chunk_id for hit in response.diagnostics.final_children] == ["c2", "c3"]
    assert [hit.rerank_rank for hit in response.diagnostics.final_children] == [1, 2]
    assert [hit.fused_rank for hit in response.diagnostics.final_children] == [2, 3]
    assert [hit.delta for hit in response.diagnostics.final_children] == [1, 1]
    assert [item.chunk_id for item in response.results] == ["c2", "c3"]
    assert response.results[0].score == pytest.approx(0.9, abs=1e-9)


def test_use_rerank_false_skips_reranker() -> None:
    reranker = FakeReranker(raise_on_call=True)
    resolver = FakeResolver(reranker=reranker)
    dense = [_leaf("a", 1), _leaf("b", 2)]
    response = asyncio.run(
        _service(
            FakeIndex(dense, []),
            reranker=reranker,
            resolver=resolver,
        ).search(
            USER,
            "query",
            SCOPE,
            use_rerank=False,
            include_diagnostics=True,
        )
    )

    assert reranker.calls == []
    assert resolver.calls == []
    assert response.diagnostics is not None
    assert response.diagnostics.timings["rerank_ms"] == 0.0
    assert all(hit.rerank_score is None for hit in response.diagnostics.final_children)
    assert [item.score for item in response.results] == pytest.approx(
        [response.diagnostics.fused[0].rrf_score,
         response.diagnostics.fused[1].rrf_score],
        abs=1e-9,
    )


# ---------------------------------------------------------------------------
# Parent expansion и dedupe
# ---------------------------------------------------------------------------


def test_two_children_of_same_section_merge_into_one_parent() -> None:
    dense = [_section("c1", 1), _section("c2", 2)]
    chunks = FakeChunks({"h_1": [_chunk("First", 0), _chunk("Second", 1)]})
    response = asyncio.run(
        _service(
            FakeIndex(dense, []),
            chunks=chunks,
            reranker=FakeReranker([0.2, 0.9]),
        ).search(USER, "query", SCOPE, include_diagnostics=True)
    )

    assert len(response.results) == 1
    parent = response.results[0]
    assert parent.parent_id == "h_1"
    assert parent.score == pytest.approx(0.9, abs=1e-9)
    assert parent.text == "First\n\nSecond"
    assert {child.chunk_id for child in parent.matched_children} == {"c1", "c2"}
    assert len(parent.matched_children) == 2
    # Повторный expansion того же родителя не читает репозиторий дважды.
    assert len(chunks.calls) == 1
    assert response.diagnostics is not None
    assert len(response.diagnostics.final_parents) == 1


def test_document_parent_is_not_expanded() -> None:
    dense = [
        _hit("c1", 1, text="A", parent_id="doc_1", parent_kind="document"),
        _hit("c2", 2, text="B", parent_id="doc_1", parent_kind="document"),
    ]
    chunks = FakeChunks({"doc_1": [_chunk("A", 0, parent_id="doc_1")]})
    index = FakeIndex(dense, [])
    response = asyncio.run(
        _service(index, chunks=chunks, reranker=FakeReranker([0.9, 0.8])).search(
            USER, "query", SCOPE
        )
    )

    assert len(response.results) == 2
    assert chunks.calls == []
    assert index.scroll_calls == []
    assert [item.text for item in response.results] == ["A", "B"]
    assert [item.parent_id for item in response.results] == ["c1", "c2"]
    assert all(item.parent_kind is ParentKind.DOCUMENT for item in response.results)
    assert all(item.truncated is False for item in response.results)


def test_parent_text_is_truncated_to_limit() -> None:
    chunks = FakeChunks({"h_1": [_chunk("x" * 400, order) for order in range(20)]})
    response = asyncio.run(
        _service(
            FakeIndex([_section("c1", 1)], []),
            chunks=chunks,
            reranker=FakeReranker([0.9]),
        ).search(USER, "query", SCOPE)
    )

    assert len(response.results) == 1
    assert len(response.results[0].text) == 6000
    assert response.results[0].truncated is True


class ScrollIndex(FakeIndex):
    def __init__(self, chunks: list[Chunk]) -> None:
        super().__init__([_section("c1", 1)], [])
        self.parent_chunks = chunks

    async def scroll_by_parent(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]:
        self.scroll_calls.append((document_id, version, parent_id))
        return list(self.parent_chunks)


def test_parent_expansion_falls_back_to_vector_index_scroll() -> None:
    index = ScrollIndex([_chunk("A", 0), _chunk("B", 1)])
    response = asyncio.run(
        _service(index, chunks=None, reranker=FakeReranker([0.9])).search(
            USER, "query", SCOPE
        )
    )

    assert response.results[0].text == "A\n\nB"
    assert index.scroll_calls == [(DOC_ID, 1, "h_1")]


def test_missing_section_parent_is_flagged() -> None:
    response = asyncio.run(
        _service(
            FakeIndex([_section("c1", 1, text="child")], []),
            chunks=FakeChunks({}),
            reranker=FakeReranker([0.9]),
        ).search(USER, "query", SCOPE)
    )

    assert len(response.results) == 1
    assert response.results[0].parent_missing is True
    assert response.results[0].text == "child"


def test_empty_results_return_empty_response() -> None:
    reranker = FakeReranker(raise_on_call=True)
    response = asyncio.run(
        _service(FakeIndex(), reranker=reranker).search(
            USER, "query", SCOPE, include_diagnostics=True
        )
    )

    assert response.results == ()
    assert reranker.calls == []
    assert response.diagnostics is not None
    assert response.diagnostics.final_children == ()
    assert response.diagnostics.final_parents == ()
    assert response.timings["total_ms"] >= 0.0


# ---------------------------------------------------------------------------
# Санитизация скоров
# ---------------------------------------------------------------------------


def test_non_finite_scores_are_sanitized_and_json_safe() -> None:
    dense = [
        _leaf("a", 1, text="A"),
        _leaf("b", 2, text="B"),
    ]
    dense[0] = _hit(
        "a",
        1,
        float("nan"),
        **_payload("A", parent_id=None, parent_kind="none", breadcrumb=None),
    )
    dense[1] = _hit(
        "b",
        2,
        float("inf"),
        **_payload("B", parent_id=None, parent_kind="none", breadcrumb=None),
    )
    reranker = FakeReranker([float("nan"), float("inf")])
    response = asyncio.run(
        _service(FakeIndex(dense, []), reranker=reranker).search(
            USER, "query", SCOPE, include_diagnostics=True
        )
    )

    assert all(item.score == 0.0 for item in response.results)
    assert response.diagnostics is not None
    assert all(
        math.isfinite(hit.score) for hit in response.diagnostics.dense_branch
    )
    encoded = json.dumps(asdict(response), allow_nan=False, default=str)
    assert "NaN" not in encoded and "Infinity" not in encoded


# ---------------------------------------------------------------------------
# Лимиты и валидация
# ---------------------------------------------------------------------------


def test_limits_are_clamped_and_visible_in_trace() -> None:
    index = FakeIndex([_leaf("a", 1)], [])
    response = asyncio.run(
        _service(index, reranker=FakeReranker()).search(
            USER,
            "query",
            SCOPE,
            top_k=10_000,
            prefetch=0,
            rerank_candidates=-5,
            use_rerank=False,
            include_diagnostics=True,
        )
    )

    assert response.limits == {
        "top_k": 1000,
        "prefetch": 1,
        "rerank_candidates": 1,
        "rrf_k": 60,
    }
    assert response.diagnostics is not None
    assert response.diagnostics.limits == response.limits
    assert index.dense_calls[0][1] == 1
    assert index.sparse_calls[0][1] == 1
    assert len(response.diagnostics.final_children) == 1


def test_invalid_limit_type_raises_before_reads() -> None:
    index = FakeIndex([_leaf("a", 1)], [])
    with pytest.raises(ValidationError):
        asyncio.run(
            _service(index).search(USER, "query", SCOPE, top_k="10")  # type: ignore[arg-type]
        )
    assert index.reads == 0


def test_incomplete_scope_and_empty_query_are_rejected() -> None:
    index = FakeIndex([_leaf("a", 1)], [])
    service = _service(index)
    with pytest.raises(ConfigurationError):
        asyncio.run(service.search(USER, "query", None))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        asyncio.run(service.search(USER, "   ", SCOPE))
    assert index.reads == 0


# ---------------------------------------------------------------------------
# ACL и диагностика
# ---------------------------------------------------------------------------


def test_diagnostics_forbidden_for_regular_user() -> None:
    index = FakeIndex([_leaf("a", 1)], [])
    embedding = FakeEmbedding()
    service = _service(index, auth=FakeAuth(admin=False), embedding=embedding)

    with pytest.raises(DiagnosticsForbiddenError):
        asyncio.run(service.search(USER, "query", SCOPE, include_diagnostics=True))

    assert index.reads == 0
    assert embedding.calls == []

    response = asyncio.run(service.search(USER, "query", SCOPE))
    assert response.diagnostics is None
    assert len(response.results) == 1


def test_diagnostics_allowed_for_admin() -> None:
    response = asyncio.run(
        _service(FakeIndex([_leaf("a", 1)], []), auth=FakeAuth(admin=True)).search(
            USER, "query", SCOPE, include_diagnostics=True
        )
    )
    assert response.diagnostics is not None
    assert response.diagnostics.limits["top_k"] == 10


def test_search_is_forbidden_before_any_read() -> None:
    index = FakeIndex([_leaf("a", 1)], [])
    embedding = FakeEmbedding()
    service = _service(index, auth=FakeAuth(can_search=False), embedding=embedding)

    with pytest.raises(PermissionDeniedError):
        asyncio.run(service.search(USER, "query", SCOPE))

    assert index.reads == 0
    assert embedding.calls == []


# ---------------------------------------------------------------------------
# Конкурентность и тайминги
# ---------------------------------------------------------------------------


class BarrierIndex(FakeIndex):
    def __init__(self) -> None:
        super().__init__([_leaf("a", 1)], [])
        self.started = 0
        self.both = asyncio.Event()

    async def _enter(self) -> None:
        self.started += 1
        if self.started >= 2:
            self.both.set()
        await asyncio.wait_for(self.both.wait(), timeout=1.0)

    async def search_dense(
        self, vector: Any, scope: RetrievalScope, top_k: int
    ) -> list[BranchHit]:
        self.dense_calls.append((scope, top_k))
        await self._enter()
        return list(self.dense_hits)

    async def search_sparse(
        self, vector: Any, scope: RetrievalScope, top_k: int
    ) -> list[BranchHit]:
        self.sparse_calls.append((scope, top_k))
        await self._enter()
        return list(self.sparse_hits)


def test_dense_and_sparse_branches_run_concurrently() -> None:
    index = BarrierIndex()
    response = asyncio.run(
        asyncio.wait_for(
            _service(index, reranker=FakeReranker()).search(
                USER, "query", SCOPE, use_rerank=False
            ),
            timeout=1.0,
        )
    )

    assert index.started == 2
    assert response.results
    assert response.timings["dense_search_ms"] >= 0.0
    assert response.timings["sparse_search_ms"] >= 0.0


def test_timings_are_complete_finite_and_total_is_maximum() -> None:
    response = asyncio.run(
        _service(
            FakeIndex([_leaf("a", 1)], [_leaf("b", 1)]),
            reranker=FakeReranker([0.7, 0.3]),
        ).search(USER, "query", SCOPE)
    )

    expected = {
        "embedding_ms",
        "sparse_ms",
        "dense_search_ms",
        "sparse_search_ms",
        "fusion_ms",
        "rerank_ms",
        "parent_ms",
        "total_ms",
    }
    assert set(response.timings) == expected
    assert all(math.isfinite(value) for value in response.timings.values())
    assert response.timings["total_ms"] >= max(
        value for key, value in response.timings.items() if key != "total_ms"
    )


# ---------------------------------------------------------------------------
# Сборка провайдеров: стенд (готовые) и прод (resolver)
# ---------------------------------------------------------------------------


def _config(rerank_model_id: str | None = "rerank-x") -> SpaceRetrievalConfig:
    return SpaceRetrievalConfig(
        space_id=SPACE_ID,
        chunking_config={"strategy": "recursive"},
        dense_model_id="dense-x",
        sparse_model_id="sparse-x",
        rerank_model_id=rerank_model_id,
        config_hash="a" * 64,
        collection_name="rag_test_aaaaaaaaaaaaaaaa",
    )


def test_resolver_builds_providers_from_space_config() -> None:
    resolver = FakeResolver()
    configs = FakeConfigRepo(_config())
    service = SearchService(
        index=FakeIndex([_leaf("a", 1)], []),
        auth=FakeAuth(),
        config_repo=configs,
        resolver=resolver,
        settings=_settings(),
    )

    response = asyncio.run(service.search(USER, "query", SCOPE))

    assert response.results
    assert resolver.calls == [
        ("dense", "dense-x"),
        ("sparse", "sparse-x"),
        ("reranker", "rerank-x"),
    ]
    assert configs.calls == 1


def test_ready_providers_do_not_touch_config_or_resolver() -> None:
    class ExplodingConfigRepo:
        async def get(self, space_id: UUID) -> SpaceRetrievalConfig | None:
            raise AssertionError("config must not be read for ready providers")

    class ExplodingResolver:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"resolver must not be used: {name}")

    service = SearchService(
        embedding=FakeEmbedding(),
        sparse=FakeSparse(),
        reranker=FakeReranker(),
        index=FakeIndex([_leaf("a", 1)], []),
        chunks=FakeChunks(),
        auth=FakeAuth(),
        config_repo=ExplodingConfigRepo(),
        resolver=ExplodingResolver(),
        settings=_settings(),
    )

    response = asyncio.run(service.search(USER, "query", SCOPE))
    assert response.results


def test_missing_space_config_fails_before_index_read() -> None:
    index = FakeIndex([_leaf("a", 1)], [])
    service = SearchService(
        index=index,
        auth=FakeAuth(),
        config_repo=FakeConfigRepo(None),
        resolver=FakeResolver(),
        settings=_settings(),
    )

    with pytest.raises(ConfigurationError):
        asyncio.run(service.search(USER, "query", SCOPE))
    assert index.reads == 0


def test_use_rerank_false_does_not_resolve_reranker() -> None:
    resolver = FakeResolver()
    service = SearchService(
        index=FakeIndex([_leaf("a", 1)], []),
        auth=FakeAuth(),
        config_repo=FakeConfigRepo(_config()),
        resolver=resolver,
        settings=_settings(),
    )

    asyncio.run(service.search(USER, "query", SCOPE, use_rerank=False))

    assert ("reranker", "rerank-x") not in resolver.calls
    assert resolver.calls == [("dense", "dense-x"), ("sparse", "sparse-x")]


# ---------------------------------------------------------------------------
# ACL-скоуп (REQ-R10/R13)
# ---------------------------------------------------------------------------


def test_scope_filters_are_passed_to_both_branches() -> None:
    scope = RetrievalScope(
        tenant_id="tenant-1",
        space_id=str(SPACE_ID),
        document_id=DOC_ID,
        document_version=3,
        block_types=("table",),
    )
    index = FakeIndex([_leaf("a", 1)], [])
    asyncio.run(
        _service(index, reranker=FakeReranker()).search(
            USER, "query", scope, use_rerank=False
        )
    )

    dense_scope, _ = index.dense_calls[0]
    sparse_scope, _ = index.sparse_calls[0]
    assert dense_scope is scope
    assert sparse_scope is scope
    assert dense_scope.block_types == ("table",)
    assert dense_scope.document_id == DOC_ID
    assert dense_scope.document_version == 3
