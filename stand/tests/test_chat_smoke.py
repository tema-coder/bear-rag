"""Offline smoke чата: stub-модели + InMemoryVectorIndex, без весов и Qdrant.

Проверяет полный путь ``perform_search`` → ``SearchService.search`` →
``record_search`` и наличие всех пяти срезов диагностики (REQ-S7…S13).
Маркер ``stand_smoke``; сеть, веса и живой Qdrant не используются.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from bear.application.search import SearchService
from bear.domain.entities import Chunk, CollectionSpec, SparseVector, VectorPoint
from bear.domain.enums import ContentBlockType, ParentKind
from bear.domain.schema import build_payload
from bear.infrastructure.auth.authorization import AllowAllAuthorization
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from stand.chat import SearchParams, perform_search, record_search
from stand.services import synthetic_user
from stand.state import StandDocument, create_state, with_document

pytestmark = pytest.mark.stand_smoke

DIMENSION = 4
CONFIG_HASH = "b" * 64
VERSION = 2


class StubEmbedding:
    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    async def embed(self, text: str) -> list[float]:
        return await self.embed_query(text)

    async def embed_batch(self, texts):
        return [await self.embed_query(text) for text in texts]


class StubSparse:
    async def encode_query(self, text: str) -> SparseVector:
        return SparseVector((1, 2), (1.0, 0.5))

    async def encode(self, text: str) -> SparseVector:
        return await self.encode_query(text)

    async def encode_batch(self, texts):
        return [await self.encode_query(text) for text in texts]


class StubReranker:
    """Детерминированные скоры по ключевым словам, без модели."""

    async def rerank(self, query: str, passages) -> list[float]:
        scores: list[float] = []
        for passage in passages:
            if "first" in passage:
                scores.append(0.9)
            elif "second" in passage:
                scores.append(0.8)
            elif "beta" in passage:
                scores.append(0.3)
            else:
                scores.append(0.1)
        return scores


class FakeChunks:
    def __init__(self, chunks) -> None:
        self._chunks = tuple(chunks)

    async def list_by_parent(self, document_id: UUID, version: int, parent_id: str):
        return [
            chunk
            for chunk in self._chunks
            if chunk.document_id == document_id
            and int(chunk.document_version) == int(version)
            and chunk.parent_id == parent_id
        ]


class SpySearchService(SearchService):
    """Фиксирует факт вызова реального ``SearchService.search``."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls: list[dict] = []

    async def search(self, user, query, scope, **kwargs):
        self.calls.append(
            {
                "user": user,
                "query": query,
                "scope": scope,
                **kwargs,
            }
        )
        return await super().search(user, query, scope, **kwargs)


def _chunk(document_id, sequence, text, parent_id, order, **overrides) -> Chunk:
    data = {
        "document_id": document_id,
        "document_version": VERSION,
        "sequence": sequence,
        "text": text,
        "token_count": max(1, len(text.split())),
        "text_for_embedding": f"enriched {text}",
        "parent_id": parent_id,
        "parent_kind": ParentKind.SECTION,
        "chunk_order": order,
        "breadcrumb": "Документ > Раздел",
        "block_type": ContentBlockType.TEXT,
    }
    data.update(overrides)
    return Chunk(id=uuid4(), **data)


def _point(chunk, space_id: str, dense, sparse_indices, sparse_values) -> VectorPoint:
    return VectorPoint(
        id=chunk.id,
        dense=dense,
        sparse=SparseVector(sparse_indices, sparse_values),
        payload=build_payload(
            chunk,
            tenant_id="stand",
            space_id=space_id,
            filename="smoke.md",
            config_hash=CONFIG_HASH,
            dense_model_id="dense-stub",
            sparse_model_id="sparse-stub",
            mime_type="text/markdown",
            created_at="2026-01-01T00:00:00+00:00",
        ),
    )


def test_chat_smoke_all_five_slices_and_export(manifest, config, tmp_path):
    document_id = uuid4()
    state = with_document(
        create_state(config, manifest),
        StandDocument(
            document_id=document_id,
            filename="smoke.md",
            markdown="# Smoke",
            version=VERSION,
        ),
    )
    c1 = _chunk(document_id, 0, "alpha first", "h_1", 0)
    c2 = _chunk(document_id, 1, "alpha second", "h_1", 1)
    c3 = _chunk(document_id, 2, "beta third", "h_2", 2)
    c4 = _chunk(
        document_id,
        3,
        "gamma leaf",
        None,
        3,
        parent_kind=ParentKind.NONE,
    )
    foreign = _chunk(uuid4(), 0, "alpha foreign", "h_1", 0)

    spec = CollectionSpec(
        name="stand-smoke",
        dense_dimension=DIMENSION,
        sparse=True,
        distance="Cosine",
        config_hash=CONFIG_HASH,
    )
    index = InMemoryVectorIndex("stand-smoke", spec)
    spy = SpySearchService(
        embedding=StubEmbedding(),
        sparse=StubSparse(),
        reranker=StubReranker(),
        index=index,
        chunks=FakeChunks((c1, c2, c3, c4)),
        auth=AllowAllAuthorization(),
    )

    async def scenario():
        await index.ensure_collection(spec)
        await index.upsert(
            [
                _point(c1, state.run_id, (1.0, 0.0, 0.0, 0.0), (1,), (1.0,)),
                _point(c2, state.run_id, (1.0, 0.1, 0.0, 0.0), (1,), (1.0,)),
                _point(c3, state.run_id, (0.0, 1.0, 0.0, 0.0), (2,), (1.0,)),
                _point(c4, state.run_id, (0.0, 0.0, 1.0, 0.0), (3,), (1.0,)),
                _point(foreign, state.run_id, (1.0, 0.0, 0.0, 0.0), (1,), (1.0,)),
            ]
        )
        services = SimpleNamespace(search_service=spy, user=synthetic_user())
        params = SearchParams(
            query="alpha",
            top_k=3,
            prefetch=10,
            rerank_candidates=4,
            use_rerank=True,
            document_only=True,
        )
        response = await perform_search(services, params, state)
        saved = record_search(state, response, params, runs_dir=tmp_path)
        return response, saved

    response, saved = asyncio.run(scenario())

    # SearchService.search действительно вызван ровно один раз с диагностикой.
    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["query"] == "alpha"
    assert call["include_diagnostics"] is True
    assert call["scope"].document_id == document_id
    assert call["top_k"] == 3

    trace = response.diagnostics
    assert trace is not None

    # Срез 1: ветки dense/sparse, только текущий документ.
    in_document_ids = {str(chunk.id) for chunk in (c1, c2, c3, c4)}
    assert trace.dense_branch
    assert trace.sparse_branch
    assert {hit.chunk_id for hit in trace.dense_branch} <= in_document_ids
    assert str(foreign.id) not in {hit.chunk_id for hit in trace.dense_branch}
    assert all(hit.rank >= 1 for hit in trace.dense_branch)

    # Срез 2: RRF-фузия с рангами и скорами обеих веток.
    assert trace.fused
    assert [hit.rrf_score for hit in trace.fused] == sorted(
        (hit.rrf_score for hit in trace.fused), reverse=True
    )
    assert all(hit.dense_rank is not None for hit in trace.fused)

    # Срез 3: кандидаты реранка (N <= rerank_candidates), скор у каждого.
    assert len(trace.rerank_candidates) == 4
    assert all(hit.rerank_score is not None for hit in trace.rerank_candidates)
    assert {hit.chunk_id for hit in trace.rerank_candidates} <= in_document_ids

    # Срез 4: top-10/top_k детей отсортирован по rerank_score desc.
    assert len(trace.final_children) == 3
    scores = [hit.rerank_score for hit in trace.final_children]
    assert scores == sorted(scores, reverse=True)
    assert [hit.chunk_id for hit in trace.final_children] == [
        str(c1.id),
        str(c2.id),
        str(c3.id),
    ]

    # Срез 5: родители дедуплицированы, matched_children виден.
    assert len(response.results) == 2
    keys = [
        (result.parent_id, result.parent_kind, result.chunk_id)
        for result in response.results
    ]
    assert len(keys) == len(set(keys))
    h1 = next(result for result in response.results if result.parent_id == "h_1")
    assert len(h1.matched_children) == 2
    assert {child.chunk_id for child in h1.matched_children} == {
        str(c1.id),
        str(c2.id),
    }
    assert h1.score == pytest.approx(0.9)
    assert h1.text == "alpha first\n\nalpha second"

    # Тайминги: все этапы и total >= max.
    timings = response.timings
    for name in (
        "embedding_ms",
        "sparse_ms",
        "dense_search_ms",
        "sparse_search_ms",
        "fusion_ms",
        "rerank_ms",
        "parent_ms",
        "total_ms",
    ):
        assert name in timings
    others = [value for key, value in timings.items() if key != "total_ms"]
    assert timings["total_ms"] >= max(others)

    # История и экспорт searches/<n>.json.
    assert len(saved.state.history) == 1
    assert saved.state.history[0].result_count == 2
    assert saved.path.is_file()
    payload = json.loads(saved.path.read_text(encoding="utf-8"))
    assert payload["query"] == "alpha"
    assert payload["document"]["document_id"] == str(document_id)
    assert payload["params"]["document_only"] is True
    assert payload["branches"]["dense"]
    assert payload["branches"]["sparse"]
    assert len(payload["fused"]) == len(trace.fused)
    assert len(payload["rerank_candidates"]) == 4
    assert len(payload["final_children"]) == 3
    assert len(payload["results"]) == 2
    assert payload["results"][0]["matched_children"]
    assert payload["timings"]["total_ms"] >= max(
        value
        for key, value in payload["timings"].items()
        if key != "total_ms"
    )
    json.dumps(payload, allow_nan=False)
