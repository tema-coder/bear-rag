"""Streamlit-страница Chunking: Markdown, чанки, embedding-текст, таблицы,
дерево и метаданные (REQ-S4/S5).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from bear.domain.enums import ContentBlockType
from stand import pipeline, ui
from stand.pages_common import (
    bootstrap_state,
    config_payload_for,
    guard,
    hydrate_chunks,
    persist,
    render_config_header,
    render_export_section,
    session,
)
from stand.state import store_session_state, with_chunks

MARKDOWN_PREVIEW_LIMIT = 20_000


def _chunk_label(chunk: Any) -> str:
    kind = getattr(chunk.block_type, "value", str(chunk.block_type))
    return (
        f"#{chunk.sequence} · {kind} · parent={chunk.parent_id or '—'} "
        f"· order={chunk.chunk_order}"
    )


def _select_chunk(chunks: tuple[Any, ...], key: str) -> Any:
    index = st.selectbox(
        "Чанк",
        range(len(chunks)),
        format_func=lambda position: _chunk_label(chunks[position]),
        key=key,
    )
    return chunks[index]


def _render_markdown(bundle: Any, document: Any) -> None:
    markdown = bundle.markdown if bundle is not None else (document.markdown if document else "")
    if not markdown:
        st.info("Markdown пуст.")
        return
    st.caption(
        f"Символов: {ui.format_number(len(markdown))}; "
        f"показаны первые {ui.format_number(MARKDOWN_PREVIEW_LIMIT)}."
    )
    st.markdown(markdown[:MARKDOWN_PREVIEW_LIMIT])
    st.download_button(
        "Скачать document.md",
        data=markdown,
        file_name="document.md",
        mime="text/markdown",
        key="chunking_download_markdown",
    )


def _render_chunks(chunks: tuple[Any, ...]) -> None:
    ui.render_dataframe(ui.chunk_rows(chunks))
    chunk = _select_chunk(chunks, "chunking_chunk_select")
    left, right = st.columns(2)
    with left:
        st.markdown("**text (raw)**")
        st.code(chunk.text or "—", language="markdown")
    with right:
        st.markdown("**text_for_embedding (enriched)**")
        st.code(chunk.text_for_embedding or "—", language="markdown")
    st.markdown("**metadata чанка**")
    st.json(dict(chunk.metadata or {}))


def _render_embeddings(chunks: tuple[Any, ...]) -> None:
    rows = tuple(
        {
            "sequence": chunk.sequence,
            "block_type": getattr(chunk.block_type, "value", str(chunk.block_type)),
            "breadcrumb": chunk.breadcrumb or "—",
            "has_enriched": bool(chunk.text_for_embedding),
            "text_for_embedding_preview": ui.preview_text(
                chunk.text_for_embedding or chunk.text, 160
            ),
        }
        for chunk in chunks
    )
    ui.render_dataframe(rows)
    chunk = _select_chunk(chunks, "chunking_embedding_select")
    st.code(chunk.text_for_embedding or "—", language="markdown")


def _render_tables(chunks: tuple[Any, ...]) -> None:
    tables = tuple(
        chunk
        for chunk in chunks
        if chunk.block_type is ContentBlockType.TABLE
        or chunk.metadata.get("block_type") == "table"
    )
    if not tables:
        st.info("Табличных чанков нет.")
        return
    st.caption(
        f"Табличных чанков: {len(tables)}. `text` — Markdown с «|», "
        "`text_for_embedding` — natural language; одна строка данных на чанк."
    )
    ui.render_dataframe(ui.table_chunk_rows(tables))
    chunk = _select_chunk(tables, "chunking_table_select")

    st.markdown("**raw Markdown (`text`)**")
    st.markdown(chunk.text or "—")
    left, right = st.columns(2)
    with left:
        st.markdown("**natural language (`text_for_embedding`)**")
        st.code(chunk.text_for_embedding or "—", language="text")
    with right:
        st.markdown("**breadcrumb**")
        st.code(chunk.breadcrumb or "—", language="text")
        st.caption(
            "`text` не содержит breadcrumb; enriched-представление содержит его, "
            "если у чанка есть родительский заголовок."
        )


def _render_tree(bundle: Any) -> None:
    if bundle is None or bundle.tree is None:
        st.info(
            "Дерево доступно для прогонов, разобранных в S4-T2 "
            "(артефакт parse.json)."
        )
        return
    lines = ui.tree_lines(bundle.tree, limit=500)
    st.caption(f"Узлов показано: {len(lines)} (pre-order, с усечением текста).")
    st.code("\n".join(lines) or "—", language="text")


def _render_metadata(state: Any, bundle: Any, chunks: tuple[Any, ...]) -> None:
    st.markdown("**Документ**")
    st.json(state.document.to_dict() if state.document is not None else {})
    st.markdown("**Метаданные разбора**")
    st.json(dict(bundle.metadata) if bundle is not None else {})
    st.markdown("**Конфигурация**")
    payload = config_payload_for(state)
    st.json(payload or state.config.to_dict())
    st.markdown("**Блоки**")
    st.caption(
        f"Блоков: {bundle.blocks_total if bundle is not None else '—'}; "
        f"чанков: {len(chunks)}."
    )


def main() -> None:
    state = hydrate_chunks(bootstrap_state())
    st.title("Chunking")
    flash = session().pop("stand_flash", None)
    if flash:
        st.success(str(flash))
    render_config_header(state)

    if state.document is None:
        st.info("Документ не загружен. Откройте страницу Upload и нажмите «Разобрать».")
        return

    chunks = tuple(state.chunks)
    if not chunks:
        st.warning("Чанков нет: выполните разбор на странице Upload.")
        return

    bundle = pipeline.load_bundle(state.run_id)

    st.subheader("Перечанковать")
    st.caption(
        "Пересборка использует текущую конфигурацию со страницы Upload и "
        "сбрасывает статистику индекса (потребуется переиндексация)."
    )
    if st.button("Перечанковать", key="chunking_rechunk"):
        if bundle is None:
            st.error("Артефакт parse.json не найден: повторите разбор на Upload.")
        else:
            result = pipeline.chunk_document(bundle.parsed, state.config)
            new_state = with_chunks(state, result.chunks)
            store_session_state(session(), new_state)
            persist(new_state)
            session()["stand_flash"] = (
                f"Чанки пересобраны: {len(result.chunks)} за {ui.format_ms(result.duration_ms)}."
            )
            st.rerun()

    tabs = st.tabs(
        ["Markdown", "Чанки", "text_for_embedding", "Таблицы", "Дерево", "Метаданные"]
    )
    with tabs[0]:
        _render_markdown(bundle, state.document)
    with tabs[1]:
        _render_chunks(chunks)
    with tabs[2]:
        _render_embeddings(chunks)
    with tabs[3]:
        _render_tables(chunks)
    with tabs[4]:
        _render_tree(bundle)
    with tabs[5]:
        _render_metadata(state, bundle, chunks)

    render_export_section(state, key_prefix="chunking")


guard(main)()
