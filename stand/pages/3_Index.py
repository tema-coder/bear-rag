"""Streamlit-страница Index: config_hash, коллекция, индексация, stats (REQ-S6)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from stand import ui
from stand.async_utils import run_sync
from stand.export import index_distribution, parent_distribution
from stand.indexing import build_index, clear_index, point_rows
from stand.models import collection_spec
from stand.pages_common import (
    bootstrap_state,
    failure_text,
    guard,
    hydrate_chunks,
    persist,
    render_config_header,
    render_export_section,
    services_for,
    session,
)
from stand.services import scope_for
from stand.state import mark_indexed, mark_not_indexed, store_session_state


def _run_index(state, services: Any, *, reindex: bool) -> None:
    chunks = tuple(state.chunks)
    if not chunks:
        st.warning("Нет чанков: выполните разбор на странице Upload.")
        return
    if state.document is None:
        st.warning("Нет документа: разбор не выполнен.")
        return
    try:
        result = run_sync(
            build_index(
                chunks,
                index=services.index,
                embedding=services.embedding,
                sparse=services.sparse,
                spec=collection_spec(services.resolution),
                scope=scope_for(state.run_id, tenant_id=state.tenant_id),
                config_hash=state.config_hash,
                dense_model_id=state.config.dense_model_id,
                sparse_model_id=state.config.sparse_model_id,
                filename=state.document.filename,
                mime_type=state.document.mime_type or None,
                delete_existing=True,
            )
        )
    except Exception as exc:  # noqa: BLE001 - без traceback (AC-5)
        st.error(failure_text(exc, "Индексация не удалась"))
        return

    new_state = mark_indexed(state, result.stats)
    store_session_state(session(), new_state)
    persist(new_state)
    verb = "Переиндексировано" if reindex else "Проиндексировано"
    session()["stand_flash"] = (
        f"{verb}: {result.written} точек за {ui.format_ms(result.duration_ms)} "
        f"(удалено старых: {result.deleted})."
    )
    st.rerun()


def _delete_index(state, services: Any) -> None:
    chunks = tuple(state.chunks)
    if not chunks:
        st.warning("Нет чанков: удалять нечего.")
        return
    try:
        removed = run_sync(
            clear_index(
                services.index,
                scope_for(state.run_id, tenant_id=state.tenant_id),
                chunks[0].document_id,
                int(chunks[0].document_version),
            )
        )
    except Exception as exc:  # noqa: BLE001 - без traceback
        st.error(failure_text(exc, "Не удалось удалить индекс"))
        return
    new_state = mark_not_indexed(state)
    store_session_state(session(), new_state)
    persist(new_state)
    session()["stand_flash"] = f"Индекс удалён: {removed} точек."
    st.rerun()


def _render_stats(state, stats: Any) -> None:
    first, second, third, fourth = st.columns(4)
    first.metric("points", ui.format_number(stats.points if stats else 0))
    second.metric("chunks", ui.format_number(len(state.chunks)))
    third.metric("dimension", ui.format_number(stats.dimension if stats else 0))
    fourth.metric("sparse", "да" if stats and stats.sparse else "нет")
    if stats is not None:
        st.caption(
            f"`VectorIndex.stats`: collection=`{stats.collection}`, "
            f"distance=`{stats.distance}`, config_hash=`{ui.format_config_hash(stats.config_hash)}`"
        )
        if stats.points == len(state.chunks):
            st.success("stats.points == len(chunks)")
        else:
            st.warning(
                f"stats.points ({stats.points}) не совпадает с числом чанков "
                f"({len(state.chunks)}) — требуется переиндексация."
            )
    else:
        st.info("Индекс ещё не построен для текущей конфигурации.")


def main() -> None:
    state = hydrate_chunks(bootstrap_state())
    st.title("Index")
    flash = session().pop("stand_flash", None)
    if flash:
        st.success(str(flash))
    render_config_header(state)

    if state.document is None:
        st.info("Документ не загружен. Откройте Upload и нажмите «Разобрать».")
        return

    chunks = tuple(state.chunks)
    services = services_for(state)
    if services is None:
        st.error("Граф стенда не собран: проверьте манифест и Qdrant.")
        return

    st.caption(
        f"Коллекция `{state.collection}` · config_hash "
        f"`{state.config_hash}` · Qdrant: {services.qdrant_target}"
    )
    _render_stats(state, state.index_stats)

    st.subheader("Действия")
    disabled = not chunks
    first, second, third = st.columns(3)
    with first:
        if st.button("Индексировать", disabled=disabled, key="index_build"):
            _run_index(state, services, reindex=False)
    with second:
        if st.button("Переиндексировать", disabled=disabled, key="index_rebuild"):
            _run_index(state, services, reindex=True)
    with third:
        if st.button("Удалить индекс", disabled=disabled, key="index_delete"):
            _delete_index(state, services)

    if not chunks:
        st.warning("Чанков нет: выполните разбор на странице Upload.")
        return

    st.subheader("Распределение по block_type")
    ui.render_dataframe(
        ui.distribution_rows(index_distribution(chunks)),
        empty_message="Нет чанков",
    )
    st.caption(
        "По parent_kind: "
        + ", ".join(f"`{name}`={count}" for name, count in parent_distribution(chunks).items())
    )

    st.subheader("Точки индекса")
    st.caption("Одна точка на чанк; id точки = chunk_id (payload по схеме BEAR).")
    ui.render_dataframe(list(point_rows(chunks)), empty_message="Нет точек")

    render_export_section(state, key_prefix="index", stats=state.index_stats)


guard(main)()
