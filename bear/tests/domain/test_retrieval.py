"""Golden/unit-тесты чистых функций retrieval (REQ-R2/R4/R7, Приложение F)."""

from __future__ import annotations

import copy
import json
import math
from typing import Any
from uuid import UUID, uuid4

import pytest

from bear.domain.dto import BranchHit, MatchedChild, ParentResult
from bear.domain.enums import ParentKind
from bear.domain.errors import ConfigurationError, ValidationError
from bear.domain.retrieval import (
    RRF_K,
    config_hash,
    dedupe_parents,
    fuse_rrf,
    sanitize_score,
)


def _hit(
    chunk_id: str,
    rank: int,
    score: float = 1.0,
    **payload: object,
) -> BranchHit:
    return BranchHit(chunk_id=chunk_id, rank=rank, score=score, payload=dict(payload))


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------


def test_rrf_matches_manual_formula_and_orders_by_score() -> None:
    dense = [_hit("a", 1), _hit("b", 2)]
    sparse = [_hit("b", 1), _hit("c", 2)]

    fused = fuse_rrf(dense, sparse)

    by_id = {hit.chunk_id: hit for hit in fused}
    assert by_id["a"].rrf_score == pytest.approx(1.0 / 61.0, abs=1e-12)
    assert by_id["b"].rrf_score == pytest.approx(1.0 / 62.0 + 1.0 / 61.0, abs=1e-12)
    assert by_id["c"].rrf_score == pytest.approx(1.0 / 62.0, abs=1e-12)
    assert [hit.chunk_id for hit in fused] == ["b", "a", "c"]
    assert by_id["b"].dense_rank == 2
    assert by_id["b"].sparse_rank == 1


def test_rrf_missing_branch_contributes_zero() -> None:
    fused = fuse_rrf([_hit("a", 1, 0.7)], [])
    assert len(fused) == 1
    assert fused[0].rrf_score == pytest.approx(1.0 / (RRF_K + 1), abs=1e-12)
    assert fused[0].dense_score == 0.7
    assert fused[0].sparse_score is None
    assert fused[0].sparse_rank is None


def test_rrf_empty_branches_return_empty_tuple() -> None:
    assert fuse_rrf([], []) == ()


def test_rrf_tie_break_is_chunk_id_ascending() -> None:
    fused = fuse_rrf([_hit("b", 1)], [_hit("a", 1)])
    assert [hit.chunk_id for hit in fused] == ["a", "b"]


def test_rrf_custom_k_and_duplicate_branch_hits_use_best_rank() -> None:
    fused = fuse_rrf(
        [_hit("a", 5), _hit("a", 2, 0.3)],
        [],
        k=0,
    )
    assert fused[0].rrf_score == pytest.approx(0.5, abs=1e-12)
    assert fused[0].dense_rank == 2
    assert fused[0].dense_score == 0.3


def test_rrf_rejects_invalid_k_and_rank() -> None:
    with pytest.raises(ValidationError):
        fuse_rrf([], [], k=-1)
    with pytest.raises(ValidationError):
        fuse_rrf([_hit("a", 0)], [])


def test_rrf_extracts_parent_context_and_preview() -> None:
    document_id = uuid4()
    payload: dict[str, Any] = {
        "parent_id": "h_1",
        "parent_kind": "section",
        "text": "x" * 500,
        "document_id": str(document_id),
        "document_version": 3,
        "chunk_order": 7,
    }
    fused = fuse_rrf([_hit("a", 1, **payload)], [])
    hit = fused[0]
    assert hit.parent_id == "h_1"
    assert hit.parent_kind is ParentKind.SECTION
    assert hit.text_preview == "x" * 300
    assert hit.document_id == document_id
    assert hit.document_version == 3
    assert hit.chunk_order == 7


def test_rrf_text_preview_wins_over_text() -> None:
    fused = fuse_rrf([_hit("a", 1, text_preview="short", text="long")], [])
    assert fused[0].text_preview == "short"


def test_rrf_does_not_mutate_inputs() -> None:
    dense_payload = {"parent_id": "h_1", "parent_kind": "section", "text": "abc"}
    sparse_payload = {"parent_id": "h_1", "parent_kind": "section", "text": "abc"}
    dense = [_hit("a", 1, 0.9, **dense_payload)]
    sparse = [_hit("a", 1, 0.4, **sparse_payload)]
    dense_copy = list(dense)
    sparse_copy = list(sparse)
    dense_payload_copy = copy.deepcopy(dense_payload)
    sparse_payload_copy = copy.deepcopy(sparse_payload)

    fuse_rrf(dense, sparse)

    assert dense == dense_copy
    assert sparse == sparse_copy
    assert dense_payload == dense_payload_copy
    assert sparse_payload == sparse_payload_copy
    assert dense[0].payload == dense_payload


# ---------------------------------------------------------------------------
# sanitize_score
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (0.5, 0.5),
        (-1.25, -1.25),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (float("-inf"), 0.0),
        (True, 1.0),
        ("0.7", 0.7),
    ],
)
def test_sanitize_score(value: object, expected: float | None) -> None:
    assert sanitize_score(value) == expected  # type: ignore[arg-type]


def test_sanitized_scores_are_json_safe() -> None:
    payload = {
        "nan": sanitize_score(float("nan")),
        "inf": sanitize_score(float("inf")),
        "missing": sanitize_score(None),
    }
    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded) == {"nan": 0.0, "inf": 0.0, "missing": None}


# ---------------------------------------------------------------------------
# dedupe_parents
# ---------------------------------------------------------------------------


def _parent(
    *,
    parent_id: str | None,
    kind: ParentKind,
    score: float,
    rrf: float,
    children: tuple[MatchedChild, ...] = (),
    document_id: UUID | None = None,
    version: int | None = 1,
    chunk_id: str | None = None,
    text: str = "text",
    truncated: bool = False,
    parent_missing: bool = False,
) -> ParentResult:
    return ParentResult(
        parent_id=parent_id,
        parent_kind=kind,
        score=score,
        rrf_score=rrf,
        matched_children=children,
        document_id=document_id,
        document_version=version,
        chunk_id=chunk_id,
        text=text,
        truncated=truncated,
        parent_missing=parent_missing,
    )


def test_dedupe_two_section_children_merge_with_max_score() -> None:
    document_id = uuid4()
    first = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.7,
        rrf=0.031,
        document_id=document_id,
        children=(MatchedChild("c1", 0.7, 0.031),),
    )
    second = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.9,
        rrf=0.029,
        document_id=document_id,
        children=(MatchedChild("c2", 0.9, 0.029),),
    )

    merged = dedupe_parents([first, second])

    assert len(merged) == 1
    assert merged[0].score == 0.9
    assert merged[0].rrf_score == 0.031
    assert [child.chunk_id for child in merged[0].matched_children] == ["c1", "c2"]
    # входы не мутированы
    assert first.score == 0.7
    assert len(first.matched_children) == 1
    assert len(second.matched_children) == 1


def test_dedupe_document_parents_are_not_merged_across_chunks() -> None:
    document_id = uuid4()
    first = _parent(
        parent_id="doc_1",
        kind=ParentKind.DOCUMENT,
        score=0.8,
        rrf=0.03,
        document_id=document_id,
        chunk_id="c1",
    )
    second = _parent(
        parent_id="doc_1",
        kind=ParentKind.DOCUMENT,
        score=0.7,
        rrf=0.02,
        document_id=document_id,
        chunk_id="c2",
    )
    merged = dedupe_parents([first, second])
    assert len(merged) == 2
    assert [item.chunk_id for item in merged] == ["c1", "c2"]


def test_dedupe_same_leaf_chunk_merges() -> None:
    document_id = uuid4()
    first = _parent(
        parent_id=None,
        kind=ParentKind.NONE,
        score=0.5,
        rrf=0.01,
        document_id=document_id,
        chunk_id="c1",
        children=(MatchedChild("c1", 0.5, 0.01),),
    )
    second = _parent(
        parent_id=None,
        kind=ParentKind.NONE,
        score=0.6,
        rrf=0.02,
        document_id=document_id,
        chunk_id="c1",
        children=(MatchedChild("c1", 0.6, 0.02),),
    )
    merged = dedupe_parents([first, second])
    assert len(merged) == 1
    assert merged[0].score == 0.6
    assert merged[0].rrf_score == 0.02
    assert merged[0].matched_children == (MatchedChild("c1", 0.6, 0.02),)


def test_dedupe_keeps_different_versions_and_documents_separate() -> None:
    document_id = uuid4()
    first = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.9,
        rrf=0.03,
        document_id=document_id,
        version=1,
    )
    second = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.8,
        rrf=0.02,
        document_id=document_id,
        version=2,
    )
    third = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.7,
        rrf=0.01,
        document_id=uuid4(),
        version=1,
    )
    assert len(dedupe_parents([first, second, third])) == 3


def test_dedupe_merges_flags_and_breadcrumb() -> None:
    document_id = uuid4()
    first = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.7,
        rrf=0.03,
        document_id=document_id,
        truncated=True,
        parent_missing=True,
    )
    second = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.6,
        rrf=0.02,
        document_id=document_id,
        truncated=False,
        parent_missing=False,
    )
    from dataclasses import replace

    second = replace(second, breadcrumb="Chapter / Section")
    merged = dedupe_parents([first, second])[0]
    assert merged.truncated is True
    assert merged.parent_missing is False
    assert merged.breadcrumb == "Chapter / Section"


def test_dedupe_sorts_by_score_desc_then_id() -> None:
    document_id = uuid4()
    first = _parent(
        parent_id="h_2",
        kind=ParentKind.SECTION,
        score=0.5,
        rrf=0.01,
        document_id=document_id,
    )
    second = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=0.5,
        rrf=0.01,
        document_id=document_id,
    )
    third = _parent(
        parent_id="h_3",
        kind=ParentKind.SECTION,
        score=0.9,
        rrf=0.01,
        document_id=document_id,
    )
    assert [item.parent_id for item in dedupe_parents([first, second, third])] == [
        "h_3",
        "h_1",
        "h_2",
    ]


def test_dedupe_empty_and_requires_identity() -> None:
    assert dedupe_parents([]) == ()
    with pytest.raises(ValidationError):
        dedupe_parents(
            [
                _parent(
                    parent_id=None,
                    kind=ParentKind.NONE,
                    score=0.1,
                    rrf=0.01,
                    chunk_id=None,
                )
            ]
        )


def test_dedupe_sanitizes_non_finite_scores() -> None:
    document_id = uuid4()
    result = _parent(
        parent_id="h_1",
        kind=ParentKind.SECTION,
        score=float("nan"),
        rrf=float("inf"),
        document_id=document_id,
    )
    merged = dedupe_parents([result])[0]
    assert merged.score == 0.0
    assert merged.rrf_score == 0.0
    assert math.isfinite(merged.score)


# ---------------------------------------------------------------------------
# config_hash
# ---------------------------------------------------------------------------


GOLDEN_CONFIG = {
    "schema_version": 1,
    "parser_version": "rag_parser@0.1.0",
    "chunker": {
        "strategy": "recursive",
        "chunk_size": 200,
        "overlap": 50,
        "threshold": None,
        "breadcrumb_max_depth": 2,
        "table_row_policy": "one_row",
    },
    "dense": {
        "id": "qwen3-embedding-0.6b",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "sha256": "8aff18562ac19dde218c9b19d2d0bc6affe6f5c3a1e1d040bc1b0fd5836069dd",
        "dimension": 1024,
        "pooling": "last_token",
        "normalize": True,
        "query_instruction_sha256": "abc123",
    },
    "sparse": {
        "id": "opensearch-neural-sparse-multilingual-v1",
        "revision": "1e0f096c2b51c234f1d20725c793e1b5b6d556db",
        "sha256": "376263a14814d0f044f727d007ccbb560d331ce7d08c7e6bca8249a6f77e8947",
        "top_terms": 256,
        "max_tokens": 512,
        "idf": True,
    },
    "payload_schema_version": 1,
}

GOLDEN_HASH = "3c15852089d3f4dca48f3510bd77ba01323d3a525b5f3804360e4e805eccced9"


def test_config_hash_golden() -> None:
    assert config_hash(GOLDEN_CONFIG) == GOLDEN_HASH


def test_config_hash_is_stable_for_key_order() -> None:
    reordered = dict(reversed(list(GOLDEN_CONFIG.items())))
    assert config_hash(reordered) == GOLDEN_HASH


def test_config_hash_changes_with_any_field() -> None:
    changed = copy.deepcopy(GOLDEN_CONFIG)
    changed["dense"]["dimension"] = 384  # type: ignore[index]
    assert config_hash(changed) != GOLDEN_HASH


def test_config_hash_does_not_mutate_input() -> None:
    snapshot = copy.deepcopy(GOLDEN_CONFIG)
    config_hash(GOLDEN_CONFIG)
    assert GOLDEN_CONFIG == snapshot


def test_config_hash_supports_domain_types() -> None:
    document_id = uuid4()
    first = config_hash({"id": document_id, "kind": ParentKind.SECTION})
    second = config_hash({"id": str(document_id), "kind": "section"})
    assert first == second


def test_config_hash_rejects_non_json_payload() -> None:
    with pytest.raises(ConfigurationError):
        config_hash({"bad": object()})
    with pytest.raises(ConfigurationError):
        config_hash({"bad": float("nan")})
