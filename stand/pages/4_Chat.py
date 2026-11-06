"""Streamlit-страница Chat: retrieval-only поиск и полная диагностика (REQ-S7…S13).

Страница — тонкая оболочка: параметры формы, вызов
``stand.chat.perform_search`` (делегирует в ``SearchService.search`` с
``include_diagnostics=True``), рендер пяти срезов и экспорт
``stand/runs/<run_id>/searches/<n>.json``.

История запросов живёт в ``StandState.history`` (``st.session_state``) и
переживает переключение страниц в рамках сессии. Ошибки показываются
человекочитаемо, без traceback; текст документов и query не логируются.
"""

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
from stand.chat import (
    DEFAULT_PREFETCH,
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_TOP_K,
    SearchParams,
    perform_search,
    record_search,
)
from stand.pages_common import (
    bootstrap_state,
    guard,
    hydrate_chunks,
    persist,
    render_config_header,
    services_for,
    session,
)
from stand.state import store_session_state

RESULT_KEY = "stand_chat_result"
EXPORT_KEY = "stand_chat_export"


def _render_branches(trace: Any, prefetch: int) -> None:
    st.subheader("Ветки dense/sparse")
    dense, sparse = st.tabs(["dense", "sparse"])
    with dense:
        st.caption(f"top-{prefetch}, ранг с 1, сырой скор")
        ui.render_dataframe(
            ui.branch_rows(trace.dense_branch, limit=prefetch),
            empty_message="Dense-ветка пуста",
        )
    with sparse:
        st.caption(f"top-{prefetch}, ранг с 1, сырой скор")
        ui.render_dataframe(
            ui.branch_rows(trace.sparse_branch, limit=prefetch),
            empty_message="Sparse-ветка пуста",
        )


def _render_export(path: Any) -> None:
    st.subheader("Экспорт поиска")
    if not isinstance(path, Path):
        st.caption("Экспорт появится после первого поиска.")
        return
    st.caption(f"`stand/runs/…/searches/{path.name}`")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        st.warning(f"Файл поиска недоступен: {ui.error_text(exc)}")
        return
    st.download_button(
        f"Скачать searches/{path.name}",
        data=text,
        file_name=f"{path.stem}-search.json",
        mime="application/json",
        key=f"chat_download_{path.stem}",
    )


def _render_response(response: Any, export_path: Any) -> None:
    trace = response.diagnostics
    st.divider()
    st.subheader(f"Результат: {response.query}")
    limits = response.limits or {}
    st.caption(
        " · ".join(
            f"{name}={limits.get(name, '—')}"
            for name in ("top_k", "prefetch", "rerank_candidates")
        )
    )

    st.subheader("Итоговая выдача (уникальные родители)")
    results = tuple(response.results)
    if not results:
        st.info("Поиск не вернул родителей: проверьте индекс и фильтр по документу.")
    for card in ui.parent_cards(results):
        with st.expander(card["title"], expanded=card["position"] <= 3):
            st.markdown(card["body"])

    if results:
        st.subheader("Parent expansion")
        st.caption("matched_children, truncated и parent_missing по каждому родителю")
        ui.render_dataframe(
            ui.search_results_rows(results, limit=max(1, len(results))),
            empty_message="Родителей нет",
        )

    if trace is None:
        st.warning("Диагностика недоступна: включите include_diagnostics.")
        return

    st.subheader("Топ-10 детей после реранка")
    st.caption("Сортировка по rerank_score desc; ровно min(top_k, кандидатов)")
    ui.render_dataframe(
        ui.final_child_rows(trace.final_children),
        empty_message="Детей после реранка нет",
    )

    st.subheader(f"Кандидаты реранка ({len(trace.rerank_candidates)})")
    st.caption("delta = fused_rank − rerank_rank (как реранкер изменил ранг)")
    ui.render_dataframe(
        ui.rerank_candidate_rows(trace.rerank_candidates),
        empty_message="Кандидатов реранка нет",
    )

    st.subheader("RRF-фузия")
    st.caption("rrf_score = Σ 1/(60 + rank); отсутствующая ветка даёт 0")
    ui.render_dataframe(
        ui.fused_rows(trace.fused),
        empty_message="Фузия пуста",
    )

    prefetch = int(limits.get("prefetch", DEFAULT_PREFETCH) or DEFAULT_PREFETCH)
    _render_branches(trace, prefetch)

    st.subheader("Тайминги")
    ui.render_dataframe(
        ui.timings_rows(response.timings),
        empty_message="Тайминги недоступны",
    )

    _render_export(export_path)


def _render_history(history: Any) -> None:
    st.subheader("История запросов")
    records = tuple(history or ())
    if not records:
        st.caption("Запросов ещё не было.")
        return
    ui.render_dataframe(
        ui.history_rows(records),
        empty_message="История пуста",
    )


def main() -> None:
    state = hydrate_chunks(bootstrap_state())
    st.title("Chat")
    render_config_header(state)

    if state.document is None:
        st.info(
            "Документ не загружен: фильтр по документу недоступен, "
            "поиск идёт по всему текущему run."
        )
    elif state.index_stats is None:
        st.info("Индекс ещё не построен: поиск может вернуть пустую выдачу.")

    document_default = state.document is not None
    with st.form("stand_chat_form"):
        query = st.text_input(
            "Запрос",
            key="stand_chat_query",
            placeholder="например: как рассчитывается страховой стаж",
        )
        first, second, third = st.columns(3)
        with first:
            top_k = st.number_input(
                "top_k",
                min_value=1,
                max_value=1000,
                value=DEFAULT_TOP_K,
                step=1,
                key="stand_chat_top_k",
            )
        with second:
            prefetch = st.number_input(
                "prefetch",
                min_value=1,
                max_value=10000,
                value=DEFAULT_PREFETCH,
                step=10,
                key="stand_chat_prefetch",
            )
        with third:
            rerank_candidates = st.number_input(
                "rerank_candidates",
                min_value=1,
                max_value=10000,
                value=DEFAULT_RERANK_CANDIDATES,
                step=5,
                key="stand_chat_rerank_candidates",
            )
        first, second = st.columns(2)
        with first:
            use_rerank = st.checkbox(
                "Реранк",
                value=state.config.rerank_model_id is not None,
                key="stand_chat_use_rerank",
            )
        with second:
            document_only = st.checkbox(
                "Только текущий документ",
                value=document_default,
                disabled=not document_default,
                help="Фильтр по document_id/version текущего run включён по умолчанию.",
                key="stand_chat_document_only",
            )
        submitted = st.form_submit_button("Искать")

    if submitted:
        try:
            params = SearchParams(
                query=query,
                top_k=int(top_k),
                prefetch=int(prefetch),
                rerank_candidates=int(rerank_candidates),
                use_rerank=bool(use_rerank),
                document_only=bool(document_only),
            )
        except Exception as exc:  # noqa: BLE001 - форма не показывает traceback
            st.error(ui.error_text(exc))
            return

        services = services_for(state)
        if services is None:
            return
        with st.spinner("Ищу и собираю диагностику…"):
            try:
                response = run_sync(perform_search(services, params, state))
                saved = record_search(state, response, params)
            except Exception as exc:  # noqa: BLE001 - без traceback (AC-5)
                st.error(f"Поиск не удался: {ui.error_text(exc)}")
                return
        store_session_state(session(), saved.state)
        persist(saved.state)
        session()[RESULT_KEY] = response
        session()[EXPORT_KEY] = saved.path
        state = saved.state

    last_response = session().get(RESULT_KEY)
    if last_response is not None:
        _render_response(last_response, session().get(EXPORT_KEY))

    _render_history(state.history)


guard(main)()
