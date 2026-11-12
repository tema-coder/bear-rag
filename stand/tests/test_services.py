"""Тесты сборки графа стенда: без PG/MinIO/Redis и без загрузки весов."""

from __future__ import annotations

import inspect
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from bear.domain.enums import Role
from bear.domain.errors import ConfigurationError
from bear.infrastructure.vector.qdrant import QdrantVectorIndex
from stand.models import resolve_config
from stand.services import (
    DEFAULT_QDRANT_URL,
    MODEL_DEVICE_ENV,
    StandServices,
    build_services,
    model_runtime_settings,
    scope_for,
    synthetic_user,
)
from stand.state import create_state


class FakeResolver:
    def __init__(self) -> None:
        self.unloaded = 0

    def unload_all(self) -> int:
        self.unloaded += 1
        return 2


class FakeQdrant:
    pass


def test_synthetic_user_is_local_system_admin():
    user = synthetic_user()
    assert user.external_subject == "stand-admin"
    assert user.metadata["role"] is Role.SYSTEM_ADMIN
    assert user.metadata["local_only"] is True
    assert str(user.id)


def test_scope_for_uses_run_as_space():
    scope = scope_for("00000000-0000-0000-0000-000000000001")
    assert scope.tenant_id == "stand"
    assert scope.space_id == "00000000-0000-0000-0000-000000000001"


def test_build_services_wires_lazy_graph_without_external_systems(manifest, config):
    resolver = FakeResolver()
    services = build_services(
        config,
        manifest=manifest,
        resolver=resolver,  # type: ignore[arg-type]
        qdrant_client=FakeQdrant(),
    )
    assert isinstance(services, StandServices)
    assert isinstance(services.index, QdrantVectorIndex)
    assert services.collection == resolve_config(config, manifest).collection
    assert services.run_id == resolve_config(config, manifest).run_id
    assert services.chunks is not None
    assert services.authorization is not None
    assert services.user.metadata["role"] is Role.SYSTEM_ADMIN
    assert services.tenant_id == "stand"
    # локальные обёртки не загружают модель при сборке
    assert resolver.unloaded == 0
    assert services.unload_models() == 2
    assert resolver.unloaded == 1


def test_build_services_accepts_state_and_preserves_run_id(manifest, config):
    state = create_state(config, manifest)
    services = build_services(
        state,
        manifest=manifest,
        resolver=FakeResolver(),  # type: ignore[arg-type]
        qdrant_client=FakeQdrant(),
    )
    assert services.run_id == state.run_id


def test_search_defaults_include_diagnostics_and_stand_profile(manifest, config):
    signature = inspect.signature(StandServices.search)
    assert signature.parameters["include_diagnostics"].default is True
    services = build_services(
        config,
        manifest=manifest,
        resolver=FakeResolver(),  # type: ignore[arg-type]
        qdrant_client=FakeQdrant(),
    )
    assert services.settings.profile == "stand"
    assert services.settings.acl_mode == "allow_all"
    assert services.qdrant_target in (DEFAULT_QDRANT_URL, None) or isinstance(
        services.qdrant_target, str
    )


def test_services_module_does_not_pull_postgres_minio_redis():
    """Границы пакета проверяются в свежем интерпретаторе.

    Глобальный ``sys.modules`` pytest-процесса непригоден: соседние тесты
    наборов ``bear``/``rag_parser`` уже импортируют ``redis`` и т.п., поэтому
    проверка зависела бы от порядка прогона. Запускаем отдельный процесс и
    смотрим только его модули.
    """

    root = Path(__file__).resolve().parents[2]
    script = (
        "import sys, stand.services; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'sqlalchemy', 'psycopg', 'asyncpg', 'minio', 'redis'}); "
        "print('forbidden=' + ','.join(bad)); "
        "sys.exit(1 if bad else 0)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_build_services_rejects_unavailable_model(manifest, config):
    unavailable = replace(config, dense_model_id="dense-missing")
    with pytest.raises(Exception, match="not available"):
        build_services(
            unavailable,
            manifest=manifest,
            resolver=FakeResolver(),  # type: ignore[arg-type]
            qdrant_client=FakeQdrant(),
        )


def test_model_runtime_settings_defaults_to_auto():
    assert model_runtime_settings({}).device == "auto"


def test_model_runtime_settings_reads_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MODEL_DEVICE_ENV, "cpu")
    assert model_runtime_settings().device == "cpu"


def test_model_runtime_settings_accepts_mps():
    assert model_runtime_settings({"BEAR_MODEL_DEVICE": "mps"}).device == "mps"


def test_build_services_uses_bear_model_device_mps_for_resolver(
    monkeypatch: pytest.MonkeyPatch, manifest, config
):
    monkeypatch.setenv(MODEL_DEVICE_ENV, "mps")
    services = build_services(
        config,
        manifest=manifest,
        qdrant_client=FakeQdrant(),
    )
    assert services.resolver.settings.device == "mps"


def test_invalid_model_device_is_configuration_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MODEL_DEVICE_ENV, "tpu")
    with pytest.raises(ConfigurationError, match=MODEL_DEVICE_ENV):
        model_runtime_settings()


def test_build_services_uses_bear_model_device_for_resolver(
    monkeypatch: pytest.MonkeyPatch, manifest, config
):
    monkeypatch.setenv(MODEL_DEVICE_ENV, "cpu")
    services = build_services(
        config,
        manifest=manifest,
        qdrant_client=FakeQdrant(),
    )
    assert services.resolver.settings.device == "cpu"


def test_build_services_invalid_device_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch, manifest, config
):
    monkeypatch.setenv(MODEL_DEVICE_ENV, "cuda:1")
    # BearSettings читает BEAR_MODEL_DEVICE и валидирует его до сборки графа.
    with pytest.raises(ConfigurationError, match="model_device"):
        build_services(
            config,
            manifest=manifest,
            qdrant_client=FakeQdrant(),
        )
