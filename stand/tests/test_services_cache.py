"""Offline-тесты кэша графа сервисов стенда (S4-T5, REQ-S17/S18).

Без моделей, GPU и Streamlit-сервера: fake-граф и обычный dict вместо
``st.session_state``.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from stand import pages_common
from stand.pages_common import (
    OOM_HINT,
    SERVICES_CACHE_KEY,
    failure_text,
    invalidate_services,
    is_oom_error,
    services_for_state,
)
from stand.state import StandConfig, StandState, create_state, with_config


class FakeGraph:
    """Минимальный двойник ``StandServices`` для проверки unload-ветки."""

    def __init__(self, name: str = "graph") -> None:
        self.name = name
        self.unloads = 0

    def unload_models(self) -> int:
        self.unloads += 1
        return 1


def _recording_factory() -> tuple[list[FakeGraph], Any]:
    built: list[FakeGraph] = []

    def factory(config: StandConfig, run_id: str | None = None, **kwargs: Any) -> FakeGraph:
        graph = FakeGraph(f"graph-{len(built)}")
        built.append(graph)
        return graph

    return built, factory


def test_same_config_and_run_return_same_graph(config: StandConfig, manifest) -> None:
    state = create_state(config, manifest)
    store: dict[str, Any] = {}
    built, factory = _recording_factory()

    first = services_for_state(state, store, factory=factory)
    second = services_for_state(state, store, factory=factory)

    assert first is second
    assert len(built) == 1
    assert store[SERVICES_CACHE_KEY][0] == (state.config_hash, state.run_id)


def test_changed_config_unloads_old_graph_before_rebuild(
    config: StandConfig, manifest
) -> None:
    state = create_state(config, manifest)
    changed = with_config(state, replace(config, chunk_size=300), manifest)
    assert changed.config_hash != state.config_hash
    store: dict[str, Any] = {}
    built, factory = _recording_factory()

    old = cast(FakeGraph, services_for_state(state, store, factory=factory))
    new = cast(FakeGraph, services_for_state(changed, store, factory=factory))

    assert old is not new
    assert old.unloads == 1
    assert new.unloads == 0
    assert len(built) == 2
    assert store[SERVICES_CACHE_KEY][0] == (changed.config_hash, changed.run_id)


def test_changed_run_id_unloads_old_graph(config: StandConfig, manifest) -> None:
    state = create_state(config, manifest)
    other = StandState(
        run_id="00000000-0000-4000-8000-000000000123",
        config=state.config,
        config_hash=state.config_hash,
        collection=state.collection,
    )
    store: dict[str, Any] = {}
    built, factory = _recording_factory()

    old = cast(FakeGraph, services_for_state(state, store, factory=factory))
    new = cast(FakeGraph, services_for_state(other, store, factory=factory))

    assert old is not new
    assert old.unloads == 1
    assert len(built) == 2


def test_invalidate_services_targets_only_matching_run(
    config: StandConfig, manifest
) -> None:
    state = create_state(config, manifest)
    store: dict[str, Any] = {}
    built, factory = _recording_factory()
    graph = cast(FakeGraph, services_for_state(state, store, factory=factory))

    assert invalidate_services(store=store, run_id="another-run") == 0
    assert store[SERVICES_CACHE_KEY][1] is graph
    assert graph.unloads == 0

    assert invalidate_services(store=store, run_id=state.run_id) == 1
    assert SERVICES_CACHE_KEY not in store
    assert graph.unloads == 1

    assert len(built) == 1


def test_invalidate_services_can_skip_unload(config: StandConfig, manifest) -> None:
    state = create_state(config, manifest)
    store: dict[str, Any] = {}
    _built, factory = _recording_factory()
    graph = cast(FakeGraph, services_for_state(state, store, factory=factory))

    assert invalidate_services(store=store, unload=False) == 1
    assert SERVICES_CACHE_KEY not in store
    assert graph.unloads == 0


def test_services_for_reuses_graph_across_streamlit_reruns(
    monkeypatch: pytest.MonkeyPatch, config: StandConfig, manifest
) -> None:
    store: dict[str, Any] = {}
    monkeypatch.setattr(pages_common, "session", lambda: store)
    monkeypatch.setattr(pages_common, "load_manifest", lambda: manifest)
    built, factory = _recording_factory()
    monkeypatch.setattr(pages_common, "build_services", factory)
    state = create_state(config, manifest)

    first = pages_common.services_for(state)
    second = pages_common.services_for(state)

    assert isinstance(first, FakeGraph)
    assert first is second
    assert len(built) == 1


def test_is_oom_error_recognizes_torch_class_and_text() -> None:
    class OutOfMemoryError(Exception):
        pass

    assert is_oom_error(OutOfMemoryError("CUDA out of memory"))
    assert is_oom_error(
        RuntimeError("CUDA out of memory. Tried to allocate 1.15 GiB. GPU 0 has ...")
    )
    assert not is_oom_error(RuntimeError("connection refused"))
    assert not is_oom_error("plain text without marker")


def test_failure_text_hides_traceback_for_oom() -> None:
    exc = RuntimeError(
        "CUDA out of memory. Tried to allocate 1.15 GiB. "
        "Traceback (most recent call last): ..."
    )

    message = failure_text(exc, "Индексация не удалась")

    assert message == OOM_HINT
    assert "Выгрузить модели" in message
    assert "minilm-l6-v2" in message
    assert "BEAR_MODEL_DEVICE=cpu" in message
    assert "Traceback" not in message
    assert "Tried to allocate" not in message


def test_failure_text_keeps_regular_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    message = failure_text(ValueError("boom"), "Индексация не удалась")
    assert message == "Индексация не удалась: boom"


def test_corrupted_cache_entry_is_rebuilt(config: StandConfig, manifest) -> None:
    state = create_state(config, manifest)
    store: dict[str, Any] = {SERVICES_CACHE_KEY: ("broken",)}
    built, factory = _recording_factory()

    graph = services_for_state(state, store, factory=factory)

    assert isinstance(graph, FakeGraph)
    assert len(built) == 1
    assert store[SERVICES_CACHE_KEY][0] == (state.config_hash, state.run_id)


def test_release_services_tolerates_unload_failure() -> None:
    class BrokenGraph:
        def unload_models(self) -> int:
            raise RuntimeError("boom")

    pages_common.release_services(BrokenGraph())  # не должно бросить


def test_release_services_uses_lazy_torch_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: calls.append(1)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    graph = FakeGraph()

    pages_common.release_services(graph)

    assert graph.unloads == 1
    assert calls == [1]


def test_release_services_skips_torch_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    pages_common.release_services(FakeGraph())  # не должно бросить


def test_release_services_ignores_empty_cache_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> None:
        raise RuntimeError("no driver")

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=boom))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    pages_common.release_services(FakeGraph())  # не должно бросить


def test_invalidate_services_on_empty_cache_returns_zero() -> None:
    assert invalidate_services(store={}) == 0
