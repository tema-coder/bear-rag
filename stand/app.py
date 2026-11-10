"""Streamlit-стенд BEAR: multipage-каркас (REQ-S1/S2/S15/S17/S18).

Запуск::

    streamlit run stand/app.py

Страницы Upload/Chunking/Index/Chat — файловые (``stand/pages/*.py``); Home
и Runs объявлены функциями. Состояние живёт в ``st.session_state`` и
``stand/runs/``; PG/MinIO/Redis не используются.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from bear.domain.errors import BearError
from stand import runs, ui
from stand.async_utils import run_sync
from stand.models import manifest_options
from stand.pages_common import (
    apply_pending_widget_reset,
    bootstrap_state,
    guard,
    invalidate_services,
    manifest,
    schedule_widget_reset,
    services_for,
    session,
)
from stand.state import (
    clear_session_state,
    state_from_record,
    store_session_state,
)


def _load_searches(run_id: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for sequence in runs.list_searches(run_id):
        try:
            result.append(runs.read_search(run_id, sequence))
        except BearError:
            continue
    return result


@guard
def home_page() -> None:
    state = bootstrap_state()
    st.title("BEAR Stand")
    st.caption(
        "Локальный стенд: Qdrant для векторов, документы и чанки — только в stand/runs/. "
        "PostgreSQL/MinIO/Redis не используются."
    )
    first, second, third, fourth = st.columns(4)
    first.metric("run_id", state.run_id[:8] + "…")
    second.metric(
        "points", ui.format_number(state.index_stats.points if state.index_stats else 0)
    )
    third.metric("chunks", ui.format_number(len(state.chunks)))
    fourth.metric("tenant", state.tenant_id)
    st.code(
        f"collection:  {state.collection}\n"
        f"config_hash: {state.config_hash}",
        language="text",
    )
    if state.stale:
        st.warning(
            "Конфигурация изменилась, требуется переиндексация. "
            "Старый run остался на диске и доступен на странице Runs."
        )
    elif state.index_stats is None:
        st.info("Индекс ещё не построен для текущей конфигурации.")

    st.subheader("Активный прогон")
    if state.document is None:
        st.info("Документ не загружен.")
    else:
        document = state.document
        st.markdown(
            f"- файл: `{document.filename}`\n"
            f"- размер: {ui.format_number(document.size)} байт\n"
            f"- document_id: `{document.document_id}`\n"
            f"- версия: {document.version}"
        )

    services = services_for(state)
    st.subheader("Модели")
    options: Mapping[Any, Sequence[Any]] = {}
    if services is None:
        try:
            options = manifest_options(manifest())
        except BearError as exc:
            ui.render_error(exc)
    else:
        options = services.models()
    ui.render_dataframe(ui.model_rows(options), empty_message="Модели не найдены")

    st.subheader("Qdrant")
    if services is None:
        st.caption("Клиент Qdrant не создан: конфигурация недоступна.")
    else:
        st.caption(f"target: {services.qdrant_target}")
        if st.button("Проверить Qdrant", key="home_check_qdrant"):
            with st.spinner("Проверяю Qdrant…"):
                status = run_sync(services.check_qdrant())
            if status.startswith("ok"):
                st.success(f"Qdrant: {status}")
            else:
                st.error(f"Qdrant: {status}")


@guard
def runs_page() -> None:
    bootstrap_state()
    st.title("Runs")
    summaries = runs.list_runs()
    ui.render_dataframe(
        ui.runs_rows(summaries),
        empty_message="Прогонов пока нет: создайте конфигурацию на странице Upload.",
    )
    if not summaries:
        return
    ids = [summary.run_id for summary in summaries]

    st.subheader("Открыть прогон")
    selected = st.selectbox("run_id", ids, key="runs_open_select")
    if st.button("Открыть", key="runs_open_button"):
        record = runs.load_run(selected)
        opened = state_from_record(record)
        store_session_state(session(), opened)
        schedule_widget_reset()
        st.success(f"Открыт прогон {opened.run_id}")
        st.rerun()

    st.subheader("Сравнить два прогона")
    first, second = st.columns(2)
    with first:
        left = st.selectbox("Левый", ids, index=0, key="runs_left_select")
    with second:
        right = st.selectbox(
            "Правый", ids, index=min(1, len(ids) - 1), key="runs_right_select"
        )
    if st.button("Сравнить", key="runs_compare_button"):
        comparison = runs.compare_runs(
            runs.load_run(left),
            _load_searches(left),
            runs.load_run(right),
            _load_searches(right),
        )
        ui.render_dataframe(ui.comparison_rows(comparison))

    st.subheader("Скачать артефакты")
    download_run = st.selectbox("Артефакты прогона", ids, key="runs_download_select")
    record = runs.load_run(download_run)
    st.download_button(
        "Скачать run.json",
        data=json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True),
        file_name=f"{download_run}-run.json",
        mime="application/json",
        key="runs_download_json",
    )
    report = runs.read_report(download_run)
    st.download_button(
        "Скачать report.md",
        data=report or "_Отчёт ещё не сформирован._\n",
        file_name=f"{download_run}-report.md",
        mime="text/markdown",
        key="runs_download_report",
    )

    st.subheader("Удалить прогон")
    delete_id = st.selectbox("Прогон для удаления", ids, key="runs_delete_select")
    st.warning(
        "Удаляется только каталог stand/runs/<run_id>. Qdrant-коллекция "
        "не удаляется без отдельного подтверждения."
    )
    confirmed = st.checkbox(
        "Подтверждаю удаление локальных артефактов",
        key="runs_delete_confirm",
    )
    if st.button("Удалить", disabled=not confirmed, key="runs_delete_button"):
        deleted = runs.delete_run(delete_id)
        if deleted:
            invalidate_services(run_id=delete_id)
            st.success(f"Прогон {delete_id} удалён")
            st.rerun()
        else:
            st.info("Прогон уже отсутствует")


def _sidebar(state) -> None:
    st.sidebar.header("Стенд")
    st.sidebar.caption(f"run_id: `{state.run_id}`")
    st.sidebar.caption(f"collection: `{state.collection}`")
    st.sidebar.caption("tenant_id: `stand`")

    services = services_for(state, notify=False)
    if services is not None:
        st.sidebar.caption(f"Qdrant: {services.qdrant_target}")
        loaded = [descriptor for descriptor in services.descriptors() if descriptor.loaded]
        st.sidebar.caption(
            "Загружено моделей: "
            + (", ".join(item.id for item in loaded) if loaded else "0")
        )
    else:
        st.sidebar.caption("Граф стенда недоступен: проверьте манифест/модели.")

    if st.sidebar.button("Выгрузить модели", key="sidebar_unload_models"):
        if services is None:
            st.sidebar.error("Граф стенда не собран")
        else:
            unloaded = services.unload_models()
            # Граф остаётся рабочим, но кэш сбрасываем: следующий rerun соберёт
            # новый resolver, а не будет держать ссылку на старый (S4-T5).
            invalidate_services(unload=False)
            st.sidebar.success(f"Выгружено моделей: {unloaded}")
            st.rerun()

    if st.sidebar.button("Сбросить состояние", key="sidebar_reset_state"):
        invalidate_services()
        clear_session_state(session())
        schedule_widget_reset()
        st.sidebar.info("Состояние сессии сброшено; прогоны на диске сохранены.")
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="BEAR Stand",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_pending_widget_reset()
    try:
        state = bootstrap_state()
    except BearError as exc:
        st.error(f"Стенд не запущен: {ui.error_text(exc)}")
        return
    except Exception as exc:  # noqa: BLE001 - без traceback (REQ-S1)
        st.error(f"Стенд не запущен: {ui.error_text(exc)}")
        return
    _sidebar(state)
    navigation = st.navigation(
        [
            st.Page(home_page, title="Home", icon="🏠", default=True),
            st.Page(
                "pages/1_Upload.py",
                title="Upload",
                icon="⬆️",
                url_path="upload",
            ),
            st.Page(
                "pages/2_Chunking.py",
                title="Chunking",
                icon="🧩",
                url_path="chunking",
            ),
            st.Page(
                "pages/3_Index.py",
                title="Index",
                icon="🗂️",
                url_path="index",
            ),
            st.Page(
                "pages/4_Chat.py",
                title="Chat",
                icon="💬",
                url_path="chat",
            ),
            st.Page(runs_page, title="Runs", icon="📁", url_path="runs"),
        ],
        position="sidebar",
    )
    navigation.run()


main()
