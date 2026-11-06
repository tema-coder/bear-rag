"""Streamlit-стенд BEAR: multipage-каркас (REQ-S1/S2/S15/S17/S18).

Запуск::

    streamlit run stand/app.py

Страницы: Home, Upload, Chunking, Index, Chat, Runs. В этой итерации
Upload настраивает конфигурацию и создаёт run, а Chunking/Index/Chat —
заглушки до S4-T2/T3. PG/MinIO/Redis не используются; состояние живёт в
``st.session_state`` и ``stand/runs/``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from bear.domain.errors import BearError
from stand import runs, ui
from stand.models import (
    CHUNKING_STRATEGIES,
    default_config,
    load_manifest,
    manifest_options,
    selectable_options,
)
from stand.services import StandServices, build_services
from stand.state import (
    CONFIG_CHANGED_MESSAGE,
    SESSION_KEY,
    StandConfig,
    StandState,
    clear_session_state,
    create_state,
    load_session_state,
    state_from_record,
    state_to_record,
    store_session_state,
    with_config,
    with_run_id,
)

PAGE_PLACEHOLDER = "Этот шаг будет реализован в следующей итерации стенда."
WIDGET_RESET_FLAG = "_stand_reset_widgets"


# ----------------------------------------------------------------------
# State / services
# ----------------------------------------------------------------------


def _session() -> MutableMapping[str, Any]:
    return cast(MutableMapping[str, Any], st.session_state)


def _clear_widget_state() -> None:
    """Сбрасывает виджеты при открытии другого run, чтобы не перезаписать его."""

    for key in list(st.session_state.keys()):
        if key == SESSION_KEY:
            continue
        if isinstance(key, str) and key.startswith(("stand_", "runs_")):
            del st.session_state[key]


def _schedule_widget_reset() -> None:
    """Удаление виджетов делается на следующем rerun, до их создания."""

    st.session_state[WIDGET_RESET_FLAG] = True


def _apply_pending_widget_reset() -> None:
    if st.session_state.pop(WIDGET_RESET_FLAG, False):
        _clear_widget_state()


def _manifest():
    return load_manifest()


def _bootstrap_state() -> StandState:
    state = load_session_state(_session())
    if state is not None:
        return state
    manifest = _manifest()
    state = create_state(default_config(manifest), manifest)
    return store_session_state(_session(), state)


@st.cache_resource(show_spinner=False)
def _services_cached(config: StandConfig, run_id: str) -> StandServices:
    manifest = load_manifest()
    return build_services(config, manifest=manifest, run_id=run_id)


def _services_for(state: StandState, *, notify: bool = True) -> StandServices | None:
    try:
        return _services_cached(state.config, state.run_id)
    except BearError as exc:
        if notify:
            st.warning(f"Граф стенда не собран: {ui.error_text(exc)}")
        return None
    except Exception as exc:  # noqa: BLE001 - UI не показывает traceback
        if notify:
            st.warning(f"Граф стенда не собран: {ui.error_text(exc)}")
        return None


def _persist(state: StandState) -> None:
    try:
        runs.save_run(state_to_record(state))
        if state.document is not None and state.document.markdown:
            runs.write_document(state.run_id, state.document.markdown)
    except Exception as exc:  # noqa: BLE001 - диск не должен ронять UI
        st.warning(f"Не удалось сохранить run: {ui.error_text(exc)}")


def _option_map(options: Sequence[Any]) -> dict[str, Any]:
    return {option.id: option for option in options}


def _select_index(ids: Sequence[str], current: str | None) -> int:
    if current in ids:
        return list(ids).index(current)  # type: ignore[arg-type]
    return 0


def _config_widgets(state: StandState, manifest: Any) -> StandState:
    all_options = manifest_options(manifest)
    st.subheader("Конфигурация")
    st.caption(
        "Модели выбираются только из configs/models.yaml. Недоступные/отключённые "
        "модели помечены и не предлагаются к выбору."
    )

    dense_options = selectable_options(all_options[_role("dense")])
    sparse_options = selectable_options(all_options[_role("sparse")])
    rerank_options = selectable_options(all_options[_role("rerank")])
    if not dense_options or not sparse_options:
        st.error("В манифесте нет доступных dense/sparse-моделей.")
        return state

    dense_ids = [option.id for option in dense_options]
    sparse_ids = [option.id for option in sparse_options]
    dense_map = _option_map(dense_options)
    sparse_map = _option_map(sparse_options)

    first, second = st.columns(2)
    with first:
        dense_id = st.selectbox(
            "Dense-модель",
            dense_ids,
            index=_select_index(dense_ids, state.config.dense_model_id),
            format_func=lambda value: dense_map[value].label,
            key="stand_dense_model",
        )
    with second:
        sparse_id = st.selectbox(
            "Sparse-модель",
            sparse_ids,
            index=_select_index(sparse_ids, state.config.sparse_model_id),
            format_func=lambda value: sparse_map[value].label,
            key="stand_sparse_model",
        )

    rerank_map = _option_map(rerank_options)
    none_value = "__none__"
    rerank_choices: list[str] = [none_value, *[option.id for option in rerank_options]]
    current_rerank = state.config.rerank_model_id
    if current_rerank not in rerank_map:
        current_rerank = none_value
    selected_rerank = st.selectbox(
        "Rerank-модель",
        rerank_choices,
        index=rerank_choices.index(current_rerank),
        format_func=lambda value: (
            "Без реранка" if value == none_value else rerank_map[value].label
        ),
        key="stand_rerank_model",
    )
    rerank_choice = None if selected_rerank == none_value else selected_rerank

    hidden = [
        option
        for options in all_options.values()
        for option in options
        if not option.selectable
    ]
    if hidden:
        st.caption(
            "Недоступны: "
            + ", ".join(f"{option.id} ({option.reason})" for option in hidden)
        )

    first, second = st.columns(2)
    with first:
        strategy = st.selectbox(
            "Метод чанкинга",
            list(CHUNKING_STRATEGIES),
            index=_select_index(list(CHUNKING_STRATEGIES), state.config.chunking_strategy),
            key="stand_chunking_strategy",
        )
    with second:
        chunk_size = st.number_input(
            "chunk_size",
            min_value=1,
            step=10,
            value=int(state.config.chunk_size),
            key="stand_chunk_size",
        )
    first, second = st.columns(2)
    with first:
        overlap = st.number_input(
            "overlap",
            min_value=0,
            step=5,
            value=int(state.config.overlap),
            key="stand_overlap",
        )
    with second:
        use_threshold = st.checkbox(
            "Порог semantic-чанкинга",
            value=state.config.threshold is not None,
            key="stand_use_threshold",
        )
        threshold = st.number_input(
            "threshold",
            min_value=0.0,
            step=0.01,
            value=float(state.config.threshold or 0.0),
            disabled=not use_threshold,
            key="stand_threshold",
        )
    sparse_top_terms = st.number_input(
        "sparse_top_terms",
        min_value=1,
        max_value=4096,
        step=64,
        value=int(state.config.sparse_top_terms),
        key="stand_sparse_top_terms",
    )

    try:
        config = StandConfig(
            dense_model_id=dense_id,
            sparse_model_id=sparse_id,
            rerank_model_id=rerank_choice,
            chunking_strategy=strategy,
            chunk_size=int(chunk_size),
            overlap=int(overlap),
            threshold=float(threshold) if use_threshold else None,
            sparse_top_terms=int(sparse_top_terms),
        )
        new_state = with_config(state, config, manifest)
    except BearError as exc:
        st.error(ui.error_text(exc))
        return state

    run_id = st.text_input(
        "run_id (= space_id, UUID)",
        value=new_state.run_id,
        help="Меняется автоматически при смене конфигурации; можно задать свой UUID.",
    )
    try:
        new_state = with_run_id(new_state, run_id)
    except BearError as exc:
        st.error(ui.error_text(exc))

    if new_state.config_hash != state.config_hash:
        st.warning(CONFIG_CHANGED_MESSAGE)

    st.code(
        "config_hash: "
        f"{new_state.config_hash}\n"
        f"collection:  {new_state.collection}\n"
        f"run_id:      {new_state.run_id}\n"
        f"tenant_id:   {new_state.tenant_id}",
        language="text",
    )
    return store_session_state(_session(), new_state)


def _role(name: str):
    from bear.domain.enums import ModelRole

    return ModelRole(name)


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------


def _guard(page: Callable[[], None]) -> Callable[[], None]:
    def wrapper() -> None:
        try:
            page()
        except BearError as exc:
            st.error(ui.error_text(exc))
        except Exception as exc:
            # Control-flow исключения Streamlit (rerun/stop) нельзя глотать.
            if type(exc).__name__ in {
                "RerunException",
                "StopException",
                "ScriptControlException",
            }:
                raise
            st.error(f"Ошибка стенда: {ui.error_text(exc)}")

    wrapper.__name__ = page.__name__
    return wrapper


@_guard
def home_page() -> None:
    state = _bootstrap_state()
    st.title("BEAR Stand")
    st.caption(
        "Локальный стенд: Qdrant для векторов, документы и чанки — только в stand/runs/. "
        "PostgreSQL/MinIO/Redis не используются."
    )
    first, second, third, fourth = st.columns(4)
    first.metric("run_id", state.run_id[:8] + "…")
    second.metric("points", ui.format_number(state.index_stats.points if state.index_stats else 0))
    third.metric("chunks", ui.format_number(len(state.chunks)))
    fourth.metric("tenant", state.tenant_id)
    st.code(
        f"collection:  {state.collection}\n"
        f"config_hash: {state.config_hash}",
        language="text",
    )
    if state.stale:
        st.warning(CONFIG_CHANGED_MESSAGE)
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

    services = _services_for(state)
    st.subheader("Модели")
    options: Mapping[Any, Sequence[Any]] = {}
    if services is None:
        try:
            options = manifest_options(_manifest())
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
                status = asyncio.run(services.check_qdrant())
            if status.startswith("ok"):
                st.success(f"Qdrant: {status}")
            else:
                st.error(f"Qdrant: {status}")


@_guard
def upload_page() -> None:
    state = _bootstrap_state()
    st.title("Upload")
    manifest = _manifest()
    state = _config_widgets(state, manifest)
    _persist(state)

    st.subheader("Документ")
    uploaded = st.file_uploader(
        "Файл документа",
        type=None,
        accept_multiple_files=False,
        key="stand_upload_file",
    )
    if uploaded is not None:
        st.info(
            f"Выбран `{uploaded.name}` ({ui.format_number(uploaded.size)} байт). "
            "Разбор и чанкинг подключаются в S4-T2; файл пока не записывается на диск."
        )
    else:
        st.caption("Поддерживаемые форматы определяет rag_parser; парсинг появится в S4-T2.")
    st.button("Отправить дальше", disabled=True, help=PAGE_PLACEHOLDER)


@_guard
def chunking_page() -> None:
    state = _bootstrap_state()
    st.title("Chunking")
    st.info(PAGE_PLACEHOLDER)
    st.caption(
        f"run_id={state.run_id}, chunks={len(state.chunks)}, "
        f"config_hash={ui.format_config_hash(state.config_hash)}"
    )


@_guard
def index_page() -> None:
    state = _bootstrap_state()
    st.title("Index")
    st.info(PAGE_PLACEHOLDER)
    st.caption(
        f"collection={state.collection}, points="
        f"{state.index_stats.points if state.index_stats else 0}"
    )


@_guard
def chat_page() -> None:
    state = _bootstrap_state()
    st.title("Chat")
    st.info(PAGE_PLACEHOLDER)
    st.caption(
        f"История запросов: {len(state.history)}. "
        "Retrieval-only чат и диагностика — S4-T3."
    )


def _load_searches(run_id: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for sequence in runs.list_searches(run_id):
        try:
            result.append(runs.read_search(run_id, sequence))
        except BearError:
            continue
    return result


@_guard
def runs_page() -> None:
    _bootstrap_state()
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
        store_session_state(_session(), opened)
        _schedule_widget_reset()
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
            st.success(f"Прогон {delete_id} удалён")
            st.rerun()
        else:
            st.info("Прогон уже отсутствует")


# ----------------------------------------------------------------------
# Sidebar / navigation
# ----------------------------------------------------------------------


def _sidebar(state: StandState) -> None:
    st.sidebar.header("Стенд")
    st.sidebar.caption(f"run_id: `{state.run_id}`")
    st.sidebar.caption(f"collection: `{state.collection}`")
    st.sidebar.caption("tenant_id: `stand`")

    services = _services_for(state, notify=False)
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
            st.sidebar.success(f"Выгружено моделей: {unloaded}")
            st.rerun()

    if st.sidebar.button("Сбросить состояние", key="sidebar_reset_state"):
        clear_session_state(_session())
        _schedule_widget_reset()
        st.sidebar.info("Состояние сессии сброшено; прогоны на диске сохранены.")
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="BEAR Stand",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_pending_widget_reset()
    try:
        state = _bootstrap_state()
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
            st.Page(upload_page, title="Upload", icon="⬆️"),
            st.Page(chunking_page, title="Chunking", icon="🧩"),
            st.Page(index_page, title="Index", icon="🗂️"),
            st.Page(chat_page, title="Chat", icon="💬"),
            st.Page(runs_page, title="Runs", icon="📁"),
        ],
        position="sidebar",
    )
    navigation.run()


main()
