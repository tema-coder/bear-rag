"""ModelResolver: LRU-1, выгрузка, descriptors, роли (REQ-M7/M8)."""

from __future__ import annotations

import pytest

from bear.domain.errors import ConfigurationError, ModelUnavailableError
from bear.infrastructure.models.manifest import ModelManifest
from bear.infrastructure.models.resolver import ModelResolver


def _entry(
    model_id: str,
    role: str,
    provider: str = "stub",
    **overrides: object,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": model_id,
        "role": role,
        "provider": provider,
        "source": "local_path",
        "path": None,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "internal",
        "sha256": "internal",
        "trust_remote_code": False,
        "enabled": True,
    }
    if role == "dense":
        entry.update({"dimension": 8, "pooling": "mean", "normalize": True})
    entry.update(overrides)
    return entry


def _manifest(*entries: dict[str, object]) -> ModelManifest:
    return ModelManifest.model_validate(
        {"schema_version": 1, "models": list(entries)}
    )


def test_same_model_id_returns_same_object() -> None:
    resolver = ModelResolver(_manifest(_entry("stub-a", "dense")))
    first = resolver.resolve_dense("stub-a")
    second = resolver.resolve_dense("stub-a")

    assert first is second
    descriptors = {item.id: item for item in resolver.descriptors()}
    assert descriptors["stub-a"].loaded is True


def test_switching_dense_model_unloads_previous() -> None:
    resolver = ModelResolver(
        _manifest(
            _entry("stub-a", "dense", dimension=8),
            _entry("stub-b", "dense", dimension=16),
        )
    )
    first = resolver.resolve_dense("stub-a")
    assert first.info().loaded is True

    second = resolver.resolve_dense("stub-b")

    assert second is not first
    assert first.info().loaded is False
    descriptors = {item.id: item for item in resolver.descriptors()}
    assert descriptors["stub-a"].loaded is False
    assert descriptors["stub-b"].loaded is True


def test_switch_does_not_touch_other_roles() -> None:
    resolver = ModelResolver(
        _manifest(
            _entry("dense-a", "dense"),
            _entry("dense-b", "dense", dimension=16),
            _entry("sparse", "sparse"),
        )
    )
    dense = resolver.resolve_dense("dense-a")
    sparse = resolver.resolve_sparse("sparse")

    resolver.resolve_dense("dense-b")

    assert dense.info().loaded is False
    assert sparse.info().loaded is True


def test_unload_and_unload_all() -> None:
    resolver = ModelResolver(
        _manifest(
            _entry("dense", "dense"),
            _entry("sparse", "sparse"),
            _entry("rerank", "rerank"),
        )
    )
    resolver.resolve_dense("dense")
    resolver.resolve_sparse("sparse")
    resolver.resolve_reranker("rerank")

    assert resolver.unload("dense") is True
    assert resolver.unload("dense") is False
    assert resolver.unload_all() == 2
    assert resolver.unload_all() == 0
    assert all(not item.loaded for item in resolver.descriptors())


def test_wrong_role_and_unknown_id_raise() -> None:
    resolver = ModelResolver(_manifest(_entry("dense", "dense")))
    with pytest.raises(ConfigurationError, match="role"):
        resolver.resolve_sparse("dense")
    with pytest.raises(ConfigurationError, match="unknown"):
        resolver.resolve_dense("absent")


def test_disabled_model_is_hidden_and_not_resolved() -> None:
    resolver = ModelResolver(
        _manifest(_entry("dense", "dense", enabled=False))
    )
    assert resolver.descriptors() == ()
    with pytest.raises(ConfigurationError, match="enabled"):
        resolver.resolve_dense("dense")


def test_unavailable_hf_model_raises_before_load(tmp_path) -> None:
    entry = {
        "id": "missing",
        "role": "dense",
        "provider": "hf_transformers",
        "source": "hf",
        "model_name": "org/missing",
        "revision": "deadbeef",
        "dimension": 8,
        "pooling": "mean",
        "normalize": True,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": "a" * 64,
        "trust_remote_code": False,
        "enabled": True,
    }
    resolver = ModelResolver(
        _manifest(entry),
        hf_cache_dir=tmp_path,
    )
    descriptor = resolver.descriptor("missing")
    assert descriptor.available is False
    with pytest.raises(ModelUnavailableError, match="not available"):
        resolver.resolve_dense("missing")


def test_descriptors_carry_manifest_fields() -> None:
    resolver = ModelResolver(
        _manifest(
            _entry(
                "stub-a",
                "dense",
                dimension=32,
                query_instruction="find passages",
                notes="ignored by descriptor",
            )
        )
    )
    descriptor = resolver.descriptors()[0]
    assert descriptor.id == "stub-a"
    assert descriptor.role.value == "dense"
    assert descriptor.provider == "stub"
    assert descriptor.source == "local_path"
    assert descriptor.dimension == 32
    assert descriptor.pooling == "mean"
    assert descriptor.normalize is True
    assert descriptor.dtype == "float32"
    assert descriptor.max_tokens == 128
    assert descriptor.license == "internal"
    assert descriptor.sha256 == "internal"
    assert descriptor.query_instruction == "find passages"
    assert descriptor.available is True
