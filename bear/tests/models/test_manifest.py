"""Манифест моделей: схема E.1, E.3, E.4 (REQ-M1…M3, REQ-M8)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bear.domain.enums import ModelRole
from bear.domain.errors import ConfigurationError
from bear.infrastructure.models.manifest import (
    DEFAULT_MANIFEST_PATH,
    ModelManifest,
    entry_available,
    load_manifest,
)

SHA = "a" * 64
REMOTE = "b" * 64


def stub_dense(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "stub",
        "role": "dense",
        "provider": "stub",
        "source": "local_path",
        "path": None,
        "dimension": 64,
        "pooling": "mean",
        "normalize": True,
        "dtype": "float32",
        "max_tokens": 512,
        "license": "internal",
        "sha256": "internal",
        "trust_remote_code": False,
        "enabled": True,
    }
    entry.update(overrides)
    return entry


def hf_dense(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "hf-dense",
        "role": "dense",
        "provider": "hf_transformers",
        "source": "hf",
        "model_name": "org/model",
        "revision": "0123456789abcdef",
        "dimension": 8,
        "pooling": "mean",
        "normalize": True,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": SHA,
        "trust_remote_code": False,
        "enabled": True,
    }
    entry.update(overrides)
    return entry


def milco(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "milco-test",
        "role": "sparse",
        "provider": "milco",
        "source": "local_path",
        "path": "milco_300m",
        "dtype": "float32",
        "max_tokens": 512,
        "license": "unknown",
        "sha256": SHA,
        "trust_remote_code": True,
        "remote_code_sha256": REMOTE,
        "enabled": True,
    }
    entry.update(overrides)
    return entry


def write_manifest(tmp_path: Path, models: list[dict[str, object]], **root: object) -> Path:
    path = tmp_path / "models.yaml"
    data = {"schema_version": 1, "models": models}
    data.update(root)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_real_manifest_loads_and_has_all_models() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)

    assert manifest.schema_version == 1
    ids = [entry.id for entry in manifest.models]
    assert len(ids) == len(set(ids)) == 8
    assert set(ids) == {
        "qwen3-embedding-0.6b",
        "minilm-l6-v2",
        "opensearch-neural-sparse-multilingual-v1",
        "milco-300m",
        "milco-650m",
        "lexical",
        "qwen3-reranker-0.6b",
        "stub",
    }
    dense = {entry.id: entry for entry in manifest.by_role(ModelRole.DENSE)}
    assert dense["qwen3-embedding-0.6b"].dimension == 1024
    assert dense["qwen3-embedding-0.6b"].pooling == "last_token"
    assert dense["minilm-l6-v2"].dimension == 384
    assert dense["minilm-l6-v2"].pooling == "mean"


def test_real_milco_entries_are_local_trusted_and_pinned() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    for model_id in ("milco-300m", "milco-650m"):
        entry = manifest.get(model_id)
        assert entry is not None
        assert entry.source == "local_path"
        assert entry.revision is None
        assert entry.trust_remote_code is True
        assert entry.remote_code_sha256 is not None
        assert len(entry.remote_code_sha256) == 64
        assert len(entry.sha256) == 64


def test_invalid_missing_dimension_reports_field(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [hf_dense(dimension=None)])
    with pytest.raises(ConfigurationError, match="dimension"):
        load_manifest(path)


def test_trust_remote_code_without_sha_rejected(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [milco(remote_code_sha256=None)])
    with pytest.raises(ConfigurationError, match="remote_code_sha256"):
        load_manifest(path)


def test_trust_remote_code_with_hf_rejected(tmp_path: Path) -> None:
    path = write_manifest(
        tmp_path,
        [hf_dense(trust_remote_code=True, remote_code_sha256=REMOTE)],
    )
    with pytest.raises(ConfigurationError, match="trust_remote_code"):
        load_manifest(path)


def test_provider_role_mismatch_reports_field(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [stub_dense(provider="milco")])
    with pytest.raises(ConfigurationError, match="provider"):
        load_manifest(path)


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [stub_dense(), stub_dense(dimension=8)])
    with pytest.raises(ConfigurationError, match="duplicate"):
        load_manifest(path)


def test_path_traversal_rejected(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [milco(path="../outside")])
    with pytest.raises(ConfigurationError, match="path"):
        load_manifest(path)


def test_hf_requires_revision(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [hf_dense(revision=None)])
    with pytest.raises(ConfigurationError, match="revision"):
        load_manifest(path)


def test_local_path_forbids_revision(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [milco(revision="deadbeef")])
    with pytest.raises(ConfigurationError, match="revision"):
        load_manifest(path)


def test_internal_sha_only_for_internal_providers(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [milco(sha256="internal")])
    with pytest.raises(ConfigurationError, match="sha256"):
        load_manifest(path)


def test_neural_sparse_requires_idf(tmp_path: Path) -> None:
    entry = {
        "id": "sparse",
        "role": "sparse",
        "provider": "neural_sparse",
        "source": "hf",
        "model_name": "org/sparse",
        "revision": "abc",
        "dtype": "float32",
        "max_tokens": 512,
        "license": "Apache-2.0",
        "sha256": SHA,
        "trust_remote_code": False,
        "enabled": True,
    }
    path = write_manifest(tmp_path, [entry])
    with pytest.raises(ConfigurationError, match="idf"):
        load_manifest(path)


def test_broken_yaml_raises_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("schema_version: [", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="YAML"):
        load_manifest(path)


def test_missing_file_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="manifest"):
        load_manifest(tmp_path / "absent.yaml")


def test_unavailable_hf_snapshot_without_network(tmp_path: Path) -> None:
    manifest = ModelManifest.model_validate(
        {"schema_version": 1, "models": [hf_dense(model_name="org/missing")]}
    )
    entry = manifest.models[0]
    assert entry_available(entry, hf_cache_dir=tmp_path) is False


def test_local_path_availability(tmp_path: Path) -> None:
    local = tmp_path / "model"
    local.mkdir()
    manifest = ModelManifest.model_validate(
        {"schema_version": 1, "models": [milco(path=str(local))]}
    )
    assert entry_available(manifest.models[0], repo_root=tmp_path) is True
    missing = ModelManifest.model_validate(
        {"schema_version": 1, "models": [milco(path=str(tmp_path / "absent"))]}
    )
    assert entry_available(missing.models[0], repo_root=tmp_path) is False


def test_stub_and_lexical_are_available_without_paths() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    for model_id in ("stub", "lexical"):
        entry = manifest.get(model_id)
        assert entry is not None
        assert entry_available(entry) is True
