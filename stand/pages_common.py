"""Общие помощники страниц стенда (REQ-S1/S2/S15/S18).

Все Streamlit-виджеты собраны здесь, чтобы файловые страницы
``stand/pages/*.py`` оставались тонкими, а ``app.py`` и страницы
использовали один и тот же bootstrap, граф сервисов и экспорт.

Импорт модуля не создаёт клиентов Qdrant и не читает диск: ``bootstrap_state``
вызывается страницей, ``build_services`` — лениво и с кэшем в
``st.session_state`` по ``(config_hash, run_id)`` (S4-T5).
"""

from __future__ import annotations

import gc
import sys
from collections.abc import Callable, MutableMapping, Sequence
from pathlib import Path
from typing import Any, cast

import streamlit as st

from bear.domain.errors import BearError
from stand import export, runs, ui
from stand.models import (
    CHUNKING_STRATEGIES,
    config_payload,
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
    create_state,
    load_session_state,
    state_from_record,
    store_session_state,
    with_config,
    with_run_id,
)

__all__ = [
    "OOM_HINT",
    "SERVICES_CACHE_KEY",
    "WIDGET_RESET_FLAG",
    "apply_pending_widget_reset",
    "bootstrap_state",
    "config_payload_for",
    "config_widgets",
    "failure_text",
    "guard",
    "hydrate_chunks",
    "invalidate_services",
    "is_oom_error",
    "manifest",
    "persist",
    "release_services",
    "render_config_header",
    "render_export_section",
    "schedule_widget_reset",
    "services_for",
    "services_for_state",
    "session",
]

WIDGET_RESET_FLAG = "_stand_reset_widgets"
SERVICES_CACHE_KEY = "_stand_services"

#: Человекочитаемый OOM: короткие действия вместо текста исключения (AC-5).
OOM_HINT = (
    "Не хватает памяти GPU (CUDA/MPS out of memory). Нажмите «Выгрузить модели» "
    "в боковой панели, выберите меньшую dense-модель (minilm-l6-v2), "
    "отключите rerank или запустите стенд с BEAR_MODEL_DEVICE=cpu."
)

_OOM_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "cuda_error_out_of_memory",
    "mps backend out of memory",
    "mps allocated",
)


def session() -> MutableMapping[str, Any]:
    return cast(MutableMapping[str, Any], st.session_state)


def manifest():
    return load_manifest()


def _clear_widget_state() -> None:
    """Сбрасывает виджеты при открытии другого run, чтобы не перезаписать его."""

    for key in list(st.session_state.keys()):
        if key == SESSION_KEY:
            continue
        if isinstance(key, str) and key.startswith(("stand_", "runs_")):
            del st.session_state[key]


def schedule_widget_reset() -> None:
    st.session_state[WIDGET_RESET_FLAG] = True


def apply_pending_widget_reset() -> None:
    if st.session_state.pop(WIDGET_RESET_FLAG, False):
        _clear_widget_state()


def bootstrap_state() -> StandState:
    state = load_session_state(session())
    if state is not None:
        return state
    model_manifest = manifest()
    created = create_state(default_config(model_manifest), model_manifest)
    return store_session_state(session(), created)


def _build_services(config: StandConfig, run_id: str) -> StandServices:
    return build_services(config, manifest=load_manifest(), run_id=run_id)


def _services_entry(
    store: MutableMapping[str, Any],
) -> tuple[tuple[str, str], StandServices] | None:
    value = store.get(SERVICES_CACHE_KEY)
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    key, _services = value
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not all(isinstance(part, str) for part in key)
    ):
        return None
    return cast(tuple[tuple[str, str], StandServices], value)


def release_services(services: Any) -> None:
    """Освобождает модели графа: ``unload_all``, ``gc`` и CUDA-кэш (REQ-S17).

    ``torch`` импортируется лениво и только если уже загружен процессом.
    """

    unload = getattr(services, "unload_models", None)
    if callable(unload):
        try:
            unload()
        except Exception:  # noqa: BLE001, S110 - сброс кэша не должен падать
            pass
    gc.collect()
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    if cuda is None:
        return
    try:
        cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110 - нет GPU/драйвера — не ошибка стенда
        pass


def services_for_state(
    state: StandState,
    store: MutableMapping[str, Any],
    *,
    factory: Callable[[StandConfig, str], StandServices] = _build_services,
) -> StandServices:
    """Возвращает граф из кэша по ``(config_hash, run_id)`` или собирает новый.

    При смене ключа старый граф выгружается **до** сборки нового: иначе на
    6-ГБ GPU новая модель не помещается рядом со старой (CUDA OOM).
    """

    key = (state.config_hash, state.run_id)
    entry = _services_entry(store)
    if entry is not None:
        cached_key, services = entry
        if cached_key == key:
            return services
        store.pop(SERVICES_CACHE_KEY, None)
        release_services(services)
    services = factory(state.config, state.run_id)
    store[SERVICES_CACHE_KEY] = (key, services)
    return services


def invalidate_services(
    *,
    store: MutableMapping[str, Any] | None = None,
    run_id: str | None = None,
    unload: bool = True,
) -> int:
    """Сбрасывает кэш графа; ``run_id`` — только если кэш относится к нему.

    Возвращает число сброшенных записей (0 или 1). ``unload=False`` — когда
    модели уже выгружены вручную («Выгрузить модели»).
    """

    target = store if store is not None else session()
    entry = _services_entry(target)
    if entry is None:
        return 0
    key, services = entry
    if run_id is not None and key[1] != run_id:
        return 0
    target.pop(SERVICES_CACHE_KEY, None)
    if unload:
        release_services(services)
    return 1


def services_for(state: StandState, *, notify: bool = True) -> StandServices | None:
    try:
        return services_for_state(state, session())
    except BearError as exc:
        if notify:
            st.warning(f"Граф стенда не собран: {ui.error_text(exc)}")
        return None
    except Exception as exc:  # noqa: BLE001 - UI не показывает traceback
        if notify:
            st.warning(f"Граф стенда не собран: {ui.error_text(exc)}")
        return None


def is_oom_error(exc: BaseException | str) -> bool:
    """Распознаёт нехватку памяти GPU по типу/тексту без импорта torch."""

    if isinstance(exc, BaseException):
        if type(exc).__name__ in {"OutOfMemoryError", "CudaOutOfMemoryError"}:
            return True
        text = str(exc)
    else:
        text = exc
    lowered = text.lower()
    return any(marker in lowered for marker in _OOM_MARKERS)


def failure_text(exc: BaseException, prefix: str) -> str:
    """Короткий текст ошибки для UI: OOM — с действиями, остальное — как раньше."""

    if is_oom_error(exc):
        return OOM_HINT
    return f"{prefix}: {ui.error_text(exc)}"


def persist(state: StandState) -> None:
    try:
        runs.save_run(_state_record(state))
        if state.document is not None and state.document.markdown:
            runs.write_document(state.run_id, state.document.markdown)
    except Exception as exc:  # noqa: BLE001 - диск не должен ронять UI
        st.warning(f"Не удалось сохранить run: {ui.error_text(exc)}")


def _state_record(state: StandState) -> dict[str, Any]:
    from stand.state import state_to_record

    return state_to_record(state)


def hydrate_chunks(state: StandState) -> StandState:
    """Лениво поднимает чанки с диска (прогон, открытый из Runs)."""

    if state.chunks:
        return state
    try:
        record = runs.load_run(state.run_id)
        chunks = tuple(
            export.chunk_from_record(item) for item in runs.read_chunks(state.run_id)
        )
    except BearError:
        return state
    if not chunks:
        return state
    hydrated = state_from_record(record, chunks=chunks)
    return store_session_state(session(), hydrated)


def config_payload_for(state: StandState) -> dict[str, Any] | None:
    try:
        return config_payload(state.config, manifest())
    except BearError:
        return None


def render_config_header(state: StandState) -> None:
    st.caption(
        f"run_id: `{state.run_id}` · config_hash: `{ui.format_config_hash(state.config_hash)}`"
        f" · collection: `{state.collection}`"
    )
    if state.stale:
        st.warning(CONFIG_CHANGED_MESSAGE)


def render_export_section(
    state: StandState,
    *,
    key_prefix: str,
    stats: Any | None = None,
) -> None:
    """Секция REQ-S14: гарантирует файлы и отдаёт их на скачивание."""

    st.subheader("Экспорт")
    try:
        paths = export.export_run(
            state,
            config_payload=config_payload_for(state),
            stats=stats,
        )
    except Exception as exc:  # noqa: BLE001 - экспорт не должен ронять страницу
        st.warning(f"Экспорт недоступен: {ui.error_text(exc)}")
        return

    st.caption(f"`stand/runs/{state.run_id}/` → run.json, document.md, chunks.jsonl, report.md")
    columns = st.columns(3)
    cards = (
        ("run.json", "run", "application/json"),
        ("chunks.jsonl", "chunks", "application/x-ndjson"),
        ("report.md", "report", "text/markdown"),
    )
    for column, (label, key, mime) in zip(columns, cards, strict=True):
        path = paths.get(key)
        if path is None:
            continue
        with column:
            st.download_button(
                label,
                data=_read_text(path),
                file_name=f"{state.run_id}-{label}",
                mime=mime,
                key=f"{key_prefix}_download_{key}",
            )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def guard(page: Callable[[], None]) -> Callable[[], None]:
    """Человекочитаемые ошибки без traceback (REQ-S1)."""

    def wrapper() -> None:
        try:
            page()
        except BearError as exc:
            st.error(ui.error_text(exc))
        except Exception as exc:
            if type(exc).__name__ in {
                "RerunException",
                "StopException",
                "ScriptControlException",
            }:
                raise
            st.error(f"Ошибка стенда: {ui.error_text(exc)}")

    wrapper.__name__ = page.__name__
    return wrapper


# ----------------------------------------------------------------------
# Конфигурация (REQ-S2)
# ----------------------------------------------------------------------


def _option_map(options: Sequence[Any]) -> dict[str, Any]:
    return {option.id: option for option in options}


def _select_index(ids: Sequence[str], current: str | None) -> int:
    if current in ids:
        return list(ids).index(current)  # type: ignore[arg-type]
    return 0


def _role(name: str):
    from bear.domain.enums import ModelRole

    return ModelRole(name)


def config_widgets(state: StandState, model_manifest: Any) -> StandState:
    all_options = manifest_options(model_manifest)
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
            index=_select_index(
                list(CHUNKING_STRATEGIES), state.config.chunking_strategy
            ),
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
        new_state = with_config(state, config, model_manifest)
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
    return store_session_state(session(), new_state)
