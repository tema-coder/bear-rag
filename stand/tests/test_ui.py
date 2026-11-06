"""Pure-тесты форматирования и таблиц UI (без Streamlit-сервера)."""

from __future__ import annotations

from types import SimpleNamespace

from bear.domain.dto import MatchedChild, ParentResult
from bear.domain.enums import ParentKind
from stand import ui
from stand.models import ModelOption
from stand.runs import ComparisonRow, RunSummary


def test_format_score_sanitizes_nonfinite():
    assert ui.format_score(None) == "—"
    assert ui.format_score(float("nan")) == "0.0000"
    assert ui.format_score(float("inf")) == "0.0000"
    assert ui.format_score(-float("inf")) == "0.0000"
    assert ui.format_score(0.123456) == "0.1235"
    assert ui.format_score("bad") == "bad"


def test_format_ms_and_number():
    assert ui.format_ms(None) == "—"
    assert ui.format_ms(float("nan")) == "0.000 ms"
    assert ui.format_ms(2.5) == "2.500 ms"
    assert ui.format_ms(125.44) == "125.4 ms"
    assert ui.format_number(1234567) == "1 234 567"
    assert ui.format_number(12.5, digits=1) == "12.5"


def test_preview_text_collapses_and_truncates():
    assert ui.preview_text("a\n\n b\tc") == "a b c"
    assert ui.preview_text("abcdef", 5) == "abcd…"
    assert ui.preview_text(None) == ""
    assert ui.preview_text("abc", 0) == "abc"


def test_chunk_rows_include_required_columns(chunk_factory):
    chunk = chunk_factory(3, text="x" * 200)
    row = ui.chunk_rows([chunk], preview=10)[0]
    assert row["sequence"] == 3
    assert row["token_count"] == 7
    assert row["block_type"] == "text"
    assert row["parent_kind"] == "section"
    assert row["parent_id"] == "h_1"
    assert row["chunk_order"] == 3
    assert row["breadcrumb"] == "Раздел > Подраздел"
    assert row["text_preview"] == "xxxxxxxxx…"
    assert row["text_for_embedding_preview"].startswith("breadcrum")


def test_model_and_runs_rows():
    option = ModelOption(
        id="dense-ok",
        role="dense",  # type: ignore[arg-type]
        label="dense-ok",
        provider="stub",
        available=True,
        enabled=True,
        loaded=False,
        dimension=64,
    )
    rows = ui.model_rows({"dense": (option,)})
    assert rows[0]["id"] == "dense-ok"
    assert rows[0]["available"] == "да"
    assert rows[0]["loaded"] == "нет"

    summary = RunSummary(
        run_id="r1",
        collection="rag_stand_x",
        config_hash="f" * 64,
        updated_at="2026-01-01",
        document="doc.md",
        points=5,
        searches=1,
        stale=False,
    )
    run_rows = ui.runs_rows([summary])
    assert run_rows[0]["config_hash"].endswith("…")
    assert run_rows[0]["points"] == 5
    assert run_rows[0]["stale"] == "нет"


def test_timings_rows_order():
    rows = ui.timings_rows(
        {
            "total_ms": 10,
            "embedding_ms": 1,
            "rerank_ms": 0,
            "custom_ms": 2,
        }
    )
    assert [row["stage"] for row in rows] == [
        "embedding_ms",
        "rerank_ms",
        "total_ms",
        "custom_ms",
    ]
    assert rows[0]["ms"] == "1.000 ms"


def test_search_results_rows_handles_parent_results():
    result = ParentResult(
        parent_id="h_1",
        parent_kind=ParentKind.SECTION,
        score=0.5,
        rrf_score=0.03,
        breadcrumb="A > B",
        text="full text",
        truncated=True,
        parent_missing=False,
        matched_children=(MatchedChild(chunk_id="c1", rerank_score=0.5, rrf_score=0.03),),
    )
    row = ui.search_results_rows([result])[0]
    assert row["rank"] == 1
    assert row["score"] == "0.5000"
    assert row["matched_children"] == 1
    assert row["truncated"] == "да"


def test_comparison_rows_and_error_text():
    rows = ui.comparison_rows([ComparisonRow("points", 1, 2)])
    assert rows[0] == {"metric": "points", "left": 1, "right": 2}
    assert ui.error_text(ValueError("boom\ntraceback")) == "boom"
    assert ui.error_text(ValueError()) == "ValueError"
    assert ui.format_config_hash("a" * 64) == "a" * 16 + "…"
    assert ui.preview_text(SimpleNamespace(text="ignored"))
