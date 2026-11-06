"""Pure-тесты таблиц и карточек Chat (REQ-S8…S13), без Streamlit-сервера."""

from __future__ import annotations

from bear.domain.dto import (
    BranchHit,
    FusedHit,
    MatchedChild,
    ParentResult,
    RerankHit,
)
from bear.domain.enums import ParentKind
from stand import ui
from stand.state import SearchRecord


def _rerank(chunk_id: str, fused: int, rank: int, score: float, **overrides):
    data = {
        "chunk_id": chunk_id,
        "fused_rank": fused,
        "rerank_rank": rank,
        "rrf_score": 1 / (60 + fused),
        "rerank_score": score,
        "dense_score": 0.5,
        "sparse_score": 0.25,
        "parent_id": "h_1",
        "parent_kind": ParentKind.SECTION,
        "text_preview": "alpha text",
        "delta": fused - rank,
    }
    data.update(overrides)
    return RerankHit(**data)


def test_branch_rows_rank_and_limit():
    hits = (
        BranchHit(chunk_id="c1", rank=1, score=0.9),
        BranchHit(chunk_id="c2", rank=2, score=0.5),
        BranchHit(chunk_id="c3", rank=3, score=float("nan")),
    )
    rows = ui.branch_rows(hits, limit=2)
    assert [row["rank"] for row in rows] == [1, 2]
    assert rows[0]["score"] == "0.9000"
    assert ui.branch_rows([hits[2]])[0]["score"] == "0.0000"


def test_fused_rows_columns_and_missing_branch():
    fused = (
        FusedHit(
            chunk_id="c2",
            rrf_score=1 / 62 + 1 / 61,
            dense_score=0.5,
            dense_rank=2,
            sparse_score=0.7,
            sparse_rank=1,
        ),
        FusedHit(
            chunk_id="c1",
            rrf_score=1 / 61,
            dense_score=0.9,
            dense_rank=1,
        ),
    )
    rows = ui.fused_rows(fused)
    assert list(rows[0]) == [
        "rank",
        "chunk_id",
        "rrf_score",
        "dense_rank",
        "dense_score",
        "sparse_rank",
        "sparse_score",
    ]
    assert rows[0]["rank"] == 1
    assert rows[0]["chunk_id"] == "c2"
    assert rows[0]["dense_rank"] == 2
    assert rows[0]["sparse_rank"] == 1
    assert rows[1]["sparse_rank"] == ui.DISPLAY_EMPTY
    assert rows[1]["sparse_score"] == ui.DISPLAY_EMPTY


def test_rerank_candidate_rows_show_delta():
    hits = (
        _rerank("c2", fused=1, rank=1, score=0.95),
        _rerank("c1", fused=2, rank=3, score=0.4),
    )
    rows = ui.rerank_candidate_rows(hits)
    assert list(rows[0]) == [
        "fused_rank",
        "chunk_id",
        "rrf_score",
        "rerank_score",
        "delta",
        "parent_id",
    ]
    assert rows[0]["rerank_score"] == "0.9500"
    assert rows[0]["delta"] == 0
    assert rows[1]["delta"] == -1


def test_final_child_rows_preserve_service_order():
    hits = (
        _rerank("c2", fused=1, rank=1, score=0.95),
        _rerank("c1", fused=2, rank=2, score=0.85),
    )
    rows = ui.final_child_rows(hits)
    assert [row["chunk_id"] for row in rows] == ["c2", "c1"]
    assert [row["rerank_rank"] for row in rows] == [1, 2]
    assert rows[0]["parent_kind"] == "section"
    assert rows[0]["text_preview"] == "alpha text"


def test_parent_cards_full_text_matched_children_and_flags():
    result = ParentResult(
        parent_id="h_1",
        parent_kind=ParentKind.SECTION,
        score=0.95,
        rrf_score=0.03,
        breadcrumb="A > B",
        text="full parent text\n\nsecond chunk",
        truncated=True,
        parent_missing=True,
        matched_children=(
            MatchedChild(chunk_id="c1", rerank_score=0.9, rrf_score=0.03),
            MatchedChild(chunk_id="c2", rerank_score=0.8, rrf_score=0.02),
        ),
    )
    card = ui.parent_cards([result])[0]
    assert card["position"] == 1
    assert "детей: 2" in card["title"]
    assert "full parent text" in card["text"]
    assert "full parent text" in card["body"]
    assert "*" not in card["text"]  # полный текст без preview-обрезки
    assert "matched_children:** 2" in card["body"]
    assert "c1" in card["body"] and "c2" in card["body"]
    assert "truncated:** да" in card["body"]
    assert "parent_missing:** да" in card["body"]


def test_parent_cards_leaf_uses_chunk_id_and_does_not_expand():
    result = ParentResult(
        parent_id=None,
        parent_kind=ParentKind.DOCUMENT,
        score=0.1,
        rrf_score=0.01,
        text="leaf text",
        chunk_id="c9",
    )
    card = ui.parent_cards([result])[0]
    assert card["parent_id"] == "c9"
    assert card["parent_kind"] == "document"
    assert card["text"] == "leaf text"


def test_history_rows():
    record = SearchRecord(
        query="alpha",
        top_k=10,
        prefetch=50,
        rerank_candidates=20,
        use_rerank=False,
        result_count=2,
        timings={"total_ms": 12.5},
    )
    row = ui.history_rows([record])[0]
    assert row["n"] == 1
    assert row["query"] == "alpha"
    assert row["use_rerank"] == "нет"
    assert row["results"] == 2
    assert row["total_ms"] == "12.5 ms"


def test_search_results_rows_expose_parent_expansion_flags():
    result = ParentResult(
        parent_id="h_1",
        parent_kind=ParentKind.SECTION,
        score=0.5,
        rrf_score=0.03,
        text="text",
        truncated=True,
        parent_missing=True,
        matched_children=(MatchedChild(chunk_id="c1"),),
    )
    row = ui.search_results_rows([result])[0]
    assert row["matched_children"] == 1
    assert row["truncated"] == "да"
    assert row["parent_missing"] == "да"
