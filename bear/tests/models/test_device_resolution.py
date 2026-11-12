"""Device-политика: ``auto`` = CUDA → MPS → CPU, явные значения как есть."""

from __future__ import annotations

import types
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError

from bear.infrastructure.models.config import (
    ModelRuntimeSettings,
    release_device_cache,
    resolve_torch_device,
)


class _Backend:
    """Минимальный бэкенд с учётом вызовов ``is_available``/``empty_cache``."""

    def __init__(self, available: bool, *, fail_cache: bool = False) -> None:
        self.available = available
        self.cache_calls = 0
        self._fail_cache = fail_cache

    def is_available(self) -> bool:
        return self.available

    def empty_cache(self) -> None:
        self.cache_calls += 1
        if self._fail_cache:
            raise RuntimeError("backend is not initialised")


def _fake_torch(
    *, cuda: bool = False, mps: bool = False
) -> tuple[Any, _Backend, _Backend]:
    cuda_backend = _Backend(cuda)
    mps_backend = _Backend(mps)
    torch_module = types.SimpleNamespace(
        cuda=cuda_backend,
        backends=types.SimpleNamespace(mps=mps_backend),
        mps=mps_backend,
    )
    return torch_module, cuda_backend, mps_backend


def test_auto_prefers_cuda() -> None:
    torch_module, _, _ = _fake_torch(cuda=True, mps=True)
    assert resolve_torch_device(torch_module, "auto") == "cuda"


def test_auto_falls_back_to_mps_without_cuda() -> None:
    torch_module, _, _ = _fake_torch(cuda=False, mps=True)
    assert resolve_torch_device(torch_module, "auto") == "mps"


def test_auto_falls_back_to_cpu() -> None:
    torch_module, _, _ = _fake_torch(cuda=False, mps=False)
    assert resolve_torch_device(torch_module, "auto") == "cpu"


def test_auto_without_backends_attribute_is_cpu() -> None:
    """Урезанный/фейковый torch может не иметь ``backends``/``mps``."""

    assert resolve_torch_device(types.SimpleNamespace(), "auto") == "cpu"


def test_auto_with_broken_backends_is_cpu() -> None:
    broken = types.SimpleNamespace(
        cuda=object(),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace()),
    )
    assert resolve_torch_device(broken, "auto") == "cpu"


def test_auto_with_raising_backend_is_cpu() -> None:
    class _Broken:
        def is_available(self) -> bool:
            raise RuntimeError("backend is not compiled")

    torch_module = types.SimpleNamespace(
        cuda=_Broken(),
        backends=types.SimpleNamespace(mps=_Broken()),
    )
    assert resolve_torch_device(torch_module, "auto") == "cpu"


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_explicit_device_is_returned_as_is(device: str) -> None:
    torch_module, _, _ = _fake_torch(cuda=False, mps=False)
    assert resolve_torch_device(torch_module, device) == device


def test_settings_accept_mps() -> None:
    assert ModelRuntimeSettings(device="mps").device == "mps"


def test_settings_reject_unknown_device() -> None:
    with pytest.raises(PydanticValidationError):
        ModelRuntimeSettings(device="tpu")


def test_release_device_cache_clears_cuda_and_mps() -> None:
    torch_module, cuda_backend, mps_backend = _fake_torch(cuda=True, mps=True)
    release_device_cache(torch_module)
    assert cuda_backend.cache_calls == 1
    assert mps_backend.cache_calls == 1


def test_release_device_cache_tolerates_missing_and_broken_backends() -> None:
    release_device_cache(types.SimpleNamespace())
    cuda_backend = _Backend(True, fail_cache=True)
    mps_backend = _Backend(True, fail_cache=True)
    release_device_cache(types.SimpleNamespace(cuda=cuda_backend, mps=mps_backend))
    assert cuda_backend.cache_calls == 1
    assert mps_backend.cache_calls == 1
