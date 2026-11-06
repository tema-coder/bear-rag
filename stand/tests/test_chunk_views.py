"""Pure-представления Chunking: таблицы, дерево, распределение (REQ-S4/S5)."""

from __future__ import annotations

from types import SimpleNamespace

from bear.domain.enums import ContentBlockType
from stand import ui


def test_table_chunk_rows_separate_markdown_and_natural_language(chunk_factory):
    chunk = chunk_factory(
        1,
        text="| a | b |\n|---|---|\n| 1 | 2 |",
        text_for_embedding="Раздел > a: 1, b: 2",
        block_type=ContentBlockType.TABLE,
        breadcrumb="Раздел",
    )
    rows = ui.table_chunk_rows([chunk])
    assert len(rows) == 1
    row = rows[0]
    assert row["table_lines"] == 3
    assert row["data_rows"] == 1
    assert row["embedding_has_breadcrumb"] is True
    assert row["text_preview"].startswith("| a | b |")
    assert "a: 1" in row["text_for_embedding_preview"]


def test_table_chunk_rows_ignore_text_chunks(chunk_factory):
    assert ui.table_chunk_rows([chunk_factory(1)]) == ()


def test_tree_lines_are_indented_preorder():
    tree = SimpleNamespace(
        type="document",
        text="",
        children=[
            SimpleNamespace(
                type="header",
                text="Раздел",
                children=[
                    SimpleNamespace(type="paragraph", text="Текст", children=[]),
                ],
            )
        ],
    )
    lines = ui.tree_lines(tree)
    assert lines[0] == "document: "
    assert lines[1] == "  header: Раздел"
    assert lines[2].startswith("    paragraph: Текст")


def test_distribution_rows_show_share():
    rows = ui.distribution_rows({"text": 3, "table": 1})
    assert [row["block_type"] for row in rows] == ["table", "text"]
    assert rows[0]["share"] == "25.0%"
    assert rows[1]["chunks"] == 3
